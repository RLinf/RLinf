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

"""Pure-CPU unit tests for OSWorldAgentEnv, OSWorldTaskDataset, and OSWorldAgentLoopWorker."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import shutil
import struct
import sys
import threading
import types
import urllib.request
import zlib
from pathlib import Path
from typing import Any

import pytest
from omegaconf import OmegaConf

from rlinf.agents.osworld import (
    OfficialOSWorldAgentFactory,
    OSWorldAgentLoopWorker,
    OSWorldTaskDataset,
)
from rlinf.agents.osworld.osworld_agent_loop import (
    _ContextLengthExceededError,
    _TransientGenerationError,
)
from rlinf.config import normalize_disk_offload_cfg, validate_env_sandbox_cfg
from rlinf.envs import EnvClient, EnvRegistry, EnvServer, Sandbox
from rlinf.envs.agent.osworld.adapter import OSWorldDesktopAdapter
from rlinf.envs.agent.osworld.env import OSWorldAgentEnv, OSWorldEnvConfig
from rlinf.envs.sandbox.base import (
    IsolationLevel,
    SandboxCapabilities,
    SandboxSpec,
)
from rlinf.workers.agent.agent_loop import GroupDiscarded, SessionBinding
from rlinf.workers.rollout.session_server.proxy import SessionDiscardedError


def _make_png_bytes(
    width: int = 32,
    height: int = 32,
    color: tuple[int, int, int] = (20, 40, 80),
    min_size: int = 1200,
) -> bytes:
    """Synthesize a valid PNG payload without requiring Pillow."""

    def _chunk(tag: bytes, data: bytes) -> bytes:
        body = tag + data
        return (
            struct.pack(">I", len(data))
            + body
            + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)
        )

    raw_rows = b"".join(b"\x00" + bytes(color) * width for _ in range(height))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw_rows, level=0))
    )
    if len(png) + 12 < min_size:
        pad_len = min_size - len(png) - 12
        png += _chunk(b"tEXt", b"pad\x00" + b"x" * pad_len)
    return png + _chunk(b"IEND", b"")


class _SimpleTokenizer:
    """Minimal byte-level tokenizer for OSWorldTaskDataset unit tests."""

    pad_token_id = 0
    eos_token_id = 1

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [byte + 10 for byte in text.encode("utf-8")]


class _FakeServiceVMSandbox(Sandbox):
    """In-memory non-recyclable Sandbox mimicking a published OSWorld KVM container."""

    name = "fake_osworld_vm"

    def __init__(
        self,
        *,
        ports: dict[str, int] | None = None,
        tracker: dict[str, Any] | None = None,
        root_dir: Path | None = None,
    ) -> None:
        super().__init__(
            network=True,
            ports=ports or {"api": 5000, "vnc": 8006, "chromium": 9222, "vlc": 8080},
        )
        self._tracker = (
            tracker if tracker is not None else {"started": [], "closed": []}
        )
        self._root_dir = root_dir

    @classmethod
    def probe(cls) -> SandboxCapabilities:
        return SandboxCapabilities(
            isolation=IsolationLevel.CONTAINER,
            supports_exec=True,
            available=True,
        )

    def clone(self) -> _FakeServiceVMSandbox:
        return _FakeServiceVMSandbox(
            ports=dict(self.ports),
            tracker=self._tracker,
            root_dir=self._root_dir,
        )

    def is_recyclable(self) -> bool:
        return False

    async def start(
        self,
        manifest: Any = None,
        spec: SandboxSpec | None = None,
    ) -> _FakeServiceVMSandbox:
        self._require_unstarted()
        resolved = self._resolve_spec(manifest, spec)
        idx = len(self._tracker["started"])
        self.instance_id = resolved.instance_id
        if self._root_dir is not None:
            wd = self._root_dir / f"vm-{idx}-{resolved.instance_id}"
            wd.mkdir(parents=True, exist_ok=True)
            self.workdir = wd
        self.endpoints = {
            port_name: f"127.0.0.1:{base_port + idx}"
            for port_name, base_port in sorted(resolved.ports.items())
        }
        self._started = True
        self._alive = True
        self._tracker["started"].append(self.instance_id)
        return self

    async def reset(self) -> None:
        self._require_alive()

    async def health(self) -> bool:
        return self._alive

    async def close(self) -> None:
        if self._alive:
            self._tracker["closed"].append(self.instance_id)
        self._alive = False
        self.endpoints = {}


class _FakePythonController:
    """In-memory stand-in for ``desktop_env.controllers.python.PythonController``."""

    def __init__(
        self,
        *,
        vm_ip: str,
        server_port: int,
        screenshots: list[bytes],
        py_eval_stdout: str = "REWARD: 0.75\n",
    ) -> None:
        self.vm_ip = vm_ip
        self.server_port = server_port
        self.screenshots = list(screenshots)
        self._shot_idx = 0
        self.py_eval_stdout = py_eval_stdout
        self.commands: list[str] = []
        self.actions: list[str] = []

    def get_screenshot(self) -> bytes:
        idx = min(self._shot_idx, len(self.screenshots) - 1)
        self._shot_idx += 1
        return self.screenshots[idx]

    def execute_action(self, action: str) -> None:
        self.actions.append(action)

    def execute_python_command(self, command: str) -> dict[str, Any]:
        self.commands.append(command)
        if "auto repeat" in command:
            return {
                "status": "success",
                "returncode": 0,
                "output": json.dumps({"x11_disabled": True, "gnome_persisted": True}),
            }
        if "_rlinf_reward.py" in command:
            return {
                "status": "success",
                "returncode": 0,
                "output": json.dumps(
                    {
                        "returncode": 0,
                        "stdout": self.py_eval_stdout,
                        "stderr": "",
                    }
                ),
            }
        return {"status": "success", "returncode": 0, "output": ""}

    def get_vm_platform(self) -> str:
        return "Linux"

    def get_vm_machine(self) -> str:
        return "x86_64"

    def get_vm_screen_size(self) -> tuple[int, int]:
        return (1920, 1080)


class _FakeSetupController:
    """In-memory stand-in for ``desktop_env.controllers.setup.SetupController``."""

    def __init__(
        self,
        *,
        vm_ip: str,
        server_port: int,
        chromium_port: int,
        vlc_port: int,
        cache_dir: str,
        client_password: str,
        screen_width: int,
        screen_height: int,
        os_type: str,
        fail_setup_counter: dict[str, int] | None = None,
    ) -> None:
        self.vm_ip = vm_ip
        self.server_port = server_port
        self.chromium_port = chromium_port
        self.vlc_port = vlc_port
        self.cache_dir = cache_dir
        self.client_password = client_password
        self.screen_width = screen_width
        self.screen_height = screen_height
        self.os_type = os_type
        self.setup_calls: list[list[dict[str, Any]]] = []
        self.uploaded_files: list[dict[str, Any]] = []
        self._fail_setup_counter = fail_setup_counter

    def reset_cache_dir(self, cache_dir: str) -> None:
        self.cache_dir = cache_dir

    def setup(self, config: list[dict[str, Any]], use_proxy: bool = False) -> bool:
        del use_proxy
        self.setup_calls.append(list(config))
        if (
            config
            and self._fail_setup_counter is not None
            and self._fail_setup_counter["remaining"] > 0
        ):
            self._fail_setup_counter["remaining"] -= 1
            return False
        for step in config:
            if step.get("type") == "upload_file":
                files = (step.get("parameters") or {}).get("files") or []
                self.uploaded_files.extend(files)
        return True

    def _upload_file_setup(self, files: list[dict[str, Any]]) -> None:
        self.uploaded_files.extend(files)


def _make_fake_osworld_loader(
    screenshots: list[bytes],
    *,
    fail_setup_times: int = 0,
    eval_errors_before_ok: int = 0,
    py_eval_stdout: str = "REWARD: 0.75\n",
):
    """Build a ``controller_loader`` returning fake OSWorld controllers/metrics/getters."""
    fail_counter = {"remaining": fail_setup_times}
    eval_err_counter = {"remaining": eval_errors_before_ok}
    created_controllers: list[_FakePythonController] = []

    class _BoundPythonController(_FakePythonController):
        def __init__(self, *, vm_ip: str, server_port: int) -> None:
            super().__init__(
                vm_ip=vm_ip,
                server_port=server_port,
                screenshots=screenshots,
                py_eval_stdout=py_eval_stdout,
            )
            created_controllers.append(self)

    class _BoundSetupController(_FakeSetupController):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(fail_setup_counter=fail_counter, **kwargs)

    metrics_mod = types.SimpleNamespace(
        exact_match=lambda actual, expected, **_kw: 1.0 if actual == expected else 0.0,
        always_pass=lambda actual, **_kw: 1.0 if actual else 0.0,
    )

    def _get_vm_file(env_adapter: Any, cfg: dict[str, Any]) -> Any:
        del env_adapter
        if eval_err_counter["remaining"] > 0:
            eval_err_counter["remaining"] -= 1
            raise ConnectionError("transient connection reset")
        if cfg.get("missing"):
            raise FileNotFoundError("missing file")
        return cfg.get("value", "ok")

    def _get_rule(env_adapter: Any, cfg: dict[str, Any]) -> Any:
        del env_adapter
        return cfg.get("expected", "ok")

    getters_mod = types.SimpleNamespace(
        get_vm_file=_get_vm_file,
        get_rule=_get_rule,
    )

    def _loader(osworld_repo: str | None) -> tuple[Any, Any, Any, Any]:
        del osworld_repo
        return _BoundPythonController, _BoundSetupController, metrics_mod, getters_mod

    return _loader, created_controllers


def _sample_task_spec(
    *,
    task_id: str = "t-1",
    config: list[dict[str, Any]] | None = None,
    evaluator: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "domain": "os",
        "task_id": task_id,
        "task_config": {
            "id": task_id,
            "instruction": "Open terminal and create result.txt",
            "config": config if config is not None else [{"type": "launch"}],
            "evaluator": evaluator
            if evaluator is not None
            else {
                "func": "exact_match",
                "result": {"type": "vm_file", "value": "done"},
                "expected": {"type": "rule", "expected": "done"},
            },
        },
    }


# ---------------------------------------------------------------------------
# 1. EnvRegistry lazy discovery, config validation, and shipped YAML checks
# ---------------------------------------------------------------------------


def test_osworld_env_registry_lazy_discovery_and_config() -> None:
    from rlinf.envs.agent_env import ToolSpec

    manifest = EnvRegistry.get("osworld")
    assert manifest.name == "osworld"
    assert manifest.batched is False
    assert manifest.sandbox == "container"
    assert manifest.image == "happysixd/osworld-docker:latest"
    assert manifest.resources is not None
    assert manifest.resources.cpu == 2.0
    assert manifest.resources.memory_mb == 6144
    assert manifest.resources.pids_limit == 512
    assert OSWorldAgentEnv.max_clients == 1
    assert "desktop_env" not in sys.modules

    tool_specs = {spec.name: spec for spec in ToolSpec.collect(OSWorldAgentEnv)}
    exec_props = tool_specs["execute_actions"].input_schema["properties"]
    assert "description" in exec_props["actions"]
    assert "description" in exec_props["pause"]

    cfg = OSWorldEnvConfig.from_cfg(
        {
            "osworld_repo": "/tmp/osworld",
            "screen_width": 1280,
            "screen_height": 720,
            "setup_sleep_s": 0.0,
            "eval_sleep_s": 0.0,
            "step_pause_s": 0.5,
            "eval_network_retries": 2,
        }
    )
    assert cfg.screen_width == 1280
    assert cfg.step_pause_s == 0.5
    assert cfg.eval_network_retries == 2

    with pytest.raises(ValueError, match="screen_width"):
        OSWorldEnvConfig(screen_width=0)
    with pytest.raises(ValueError, match="eval_network_retries"):
        OSWorldEnvConfig(eval_network_retries=0)


def test_osworld_example_yaml_configs_validate_cleanly() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    cfg_dir = repo_root / "examples" / "agent" / "osworld" / "config"

    base_cfg = OmegaConf.load(cfg_dir / "train_qwen3_5_4b_osworld_async.yaml")
    validate_env_sandbox_cfg(base_cfg)
    offload = normalize_disk_offload_cfg(
        base_cfg.session_server.disk_offload, validate_ranges=True
    )
    assert offload["dir"] == "/dev/shm/rlinf_osworld_offload"
    assert offload["shared_storage"] is True

    node2_override = OmegaConf.load(
        cfg_dir / "train_qwen3_5_4b_osworld_2node_async.yaml"
    )
    merged_2node = OmegaConf.merge(base_cfg, node2_override)
    validate_env_sandbox_cfg(merged_2node)
    assert list(merged_2node.env.train.endpoint) == ["http://127.0.0.1:18080"]
    assert (
        merged_2node.session_server.disk_offload.dir
        == "/mnt/shared/rlinf_osworld_offload"
    )
    assert base_cfg.rollout.sglang.env.SGLANG_MM_PRECOMPUTE_HASH == "1"
    assert "step_pause_s" not in base_cfg.env.train

    standalone_cfg = OmegaConf.load(cfg_dir / "osworld_env_server.yaml")
    validate_env_sandbox_cfg(standalone_cfg)
    assert standalone_cfg.env.train.env_type == "osworld"
    assert standalone_cfg.env.train.warm_concurrency == 8
    assert standalone_cfg.sandboxes.osworld_vm.keep_entrypoint is True
    assert list(standalone_cfg.sandboxes.osworld_vm.tmpfs) == ["/storage:rw,size=8g"]
    assert base_cfg.env.train.warm_concurrency == 8
    assert list(base_cfg.sandboxes.osworld_vm.tmpfs) == ["/storage:rw,size=8g"]

    from rlinf.envs.sandbox import ContainerSandbox

    sb_cfg = OmegaConf.to_container(standalone_cfg.sandboxes.osworld_vm, resolve=True)
    sb = ContainerSandbox.from_config(sb_cfg)
    assert sb.tmpfs == ("/storage:rw,size=8g",)
    assert sb.enforce_resource_limits is True
    assert sb.volumes == (
        f"{os.path.abspath('./osworld_vm/Ubuntu.qcow2')}:/System.qcow2:ro",
    )
    sb_dind = ContainerSandbox.from_config({**sb_cfg, "enforce_resource_limits": False})
    assert sb_dind.enforce_resource_limits is False

    # ContainerSandbox resolves relative/tilde host bind-mounts while preserving
    # absolute bind-mounts, Docker named volumes, and anonymous volumes.
    sb_vols = ContainerSandbox(
        image="happysixd/osworld-docker:latest",
        volumes=[
            "./rel/a.qcow2:/System.qcow2:ro",
            "../parent/b:/mnt/b",
            "~/home_img/c:/mnt/c:ro",
            "/abs/d:/mnt/d:rw",
            "named_vol:/var/lib/data:rw",
            "/anon_only",
        ],
    )
    assert sb_vols.volumes == (
        f"{os.path.abspath('./rel/a.qcow2')}:/System.qcow2:ro",
        f"{os.path.abspath('../parent/b')}:/mnt/b",
        f"{os.path.abspath(os.path.expanduser('~/home_img/c'))}:/mnt/c:ro",
        "/abs/d:/mnt/d:rw",
        "named_vol:/var/lib/data:rw",
        "/anon_only",
    )


# ---------------------------------------------------------------------------
# 2. OSWorldDesktopAdapter unit tests
# ---------------------------------------------------------------------------


def test_osworld_desktop_adapter_rewards_wait_cache_and_evaluators(
    tmp_path: Path,
) -> None:
    assert OSWorldDesktopAdapter.parse_python_reward("log\nREWARD: 0.75\n") == 0.75
    assert OSWorldDesktopAdapter.parse_python_reward("noise\n1.5\n") == 1.0
    assert OSWorldDesktopAdapter.parse_python_reward("no score") == 0.0

    # wait_for_screenshot and capture_screenshot skip empty / corrupt PNGs until a valid PNG arrives.
    valid_png = _make_png_bytes(32, 32, (10, 20, 30), min_size=1400)
    corrupt_zero_chunk_png = valid_png[:33] + b"\x00" * 64
    assert OSWorldDesktopAdapter.is_valid_png(valid_png) is True
    assert OSWorldDesktopAdapter.is_valid_png(corrupt_zero_chunk_png) is False
    assert OSWorldDesktopAdapter.is_valid_png(valid_png[:-12]) is False
    with pytest.raises(ValueError, match="invalid or truncated PNG"):
        OSWorldAgentLoopWorker._extract_screenshot_bytes(
            {"screenshot": corrupt_zero_chunk_png}
        )

    loader, controllers = _make_fake_osworld_loader(
        [
            b"",
            b"tiny",
            corrupt_zero_chunk_png,
            valid_png,
            corrupt_zero_chunk_png,
            valid_png,
        ],
        eval_errors_before_ok=1,
    )
    py_cls, setup_cls, metrics_mod, getters_mod = loader(None)

    shared_cache = tmp_path / "shared_cache"
    shared_cache.mkdir()
    url = "https://example.invalid/assets/report.pdf"
    from uuid import NAMESPACE_URL, uuid5

    cached_name = f"{uuid5(NAMESPACE_URL, url)}_report.pdf"
    (shared_cache / cached_name).write_bytes(b"PDF-DATA")

    adapter = OSWorldDesktopAdapter(
        vm_ip="127.0.0.1",
        server_port=5100,
        chromium_port=9300,
        vlc_port=8500,
        cache_dir_base=str(tmp_path / "cache"),
        client_password="pw",
        screen_width=1920,
        screen_height=1080,
        os_type="Ubuntu",
        python_controller_cls=py_cls,
        setup_controller_cls=setup_cls,
        metrics_mod=metrics_mod,
        getters_mod=getters_mod,
        setup_sleep_s=0.0,
        eval_sleep_s=0.0,
        shared_url_cache_dir=str(shared_cache),
    )

    ready_shot = adapter.wait_for_screenshot(
        timeout_s=5.0, min_bytes=1000, interval_s=0.01
    )
    assert ready_shot == valid_png
    adapter.disable_key_autorepeat()
    assert any("auto repeat" in cmd for cmd in controllers[0].commands)

    # Shared URL cache populates task cache via symlink without network requests.
    task_cfg = {
        "id": "dl-1",
        "instruction": "Read report",
        "config": [
            {
                "type": "download",
                "parameters": {
                    "files": [{"url": url, "path": "/home/user/report.pdf"}]
                },
            }
        ],
        "evaluator": {
            "func": ["exact_match", "exact_match"],
            "conj": "or",
            "result": [
                {"type": "vm_file", "missing": True},
                {"type": "vm_file", "value": "matched"},
            ],
            "expected": [
                {"type": "rule", "expected": "x"},
                {"type": "rule", "expected": "matched"},
            ],
        },
    }
    init_shot = adapter.setup_task(task_cfg)
    assert init_shot == valid_png
    assert (Path(adapter.cache_dir) / cached_name).exists()

    # Transient ConnectionError during evaluate() retries and succeeds; empty
    # postconfig does not trigger a redundant setup_controller.setup([]) call.
    setup_calls_before_eval = len(adapter.setup_controller.setup_calls)
    assert adapter.evaluate(network_retries=2) == 1.0
    assert len(adapter.setup_controller.setup_calls) == setup_calls_before_eval

    # Python evaluator uploads via public setup([{"type": "upload_file", ...}])
    # and parses REWARD: <float>; remote URL-only python evaluators fail fast.
    with pytest.raises(ValueError, match="local_path"):
        adapter.setup_task(
            {
                "id": "py-url",
                "instruction": "Remote script",
                "config": [],
                "evaluator": {
                    "type": "python",
                    "url": "https://example.invalid/eval.py",
                },
            }
        )

    py_script = tmp_path / "reward.py"
    py_script.write_text("print('REWARD: 0.75')\n", encoding="utf-8")
    adapter.setup_task(
        {
            "id": "py-1",
            "instruction": "Run script",
            "config": [],
            "evaluator": {"type": "python", "local_path": str(py_script)},
        }
    )
    assert adapter.evaluate() == pytest.approx(0.75)
    assert adapter.setup_controller.uploaded_files[-1]["local_path"] == str(py_script)

    # Missing local python evaluator fails fast without retrying.
    missing_script = tmp_path / "does_not_exist.py"
    adapter.setup_task(
        {
            "id": "py-missing",
            "instruction": "Missing script",
            "config": [],
            "evaluator": {"type": "python", "local_path": str(missing_script)},
        }
    )
    eval_calls = 0
    orig_eval_once = adapter._evaluate_once

    def _counting_eval_once() -> float:
        nonlocal eval_calls
        eval_calls += 1
        return orig_eval_once()

    adapter._evaluate_once = _counting_eval_once  # type: ignore[method-assign]
    with pytest.raises(FileNotFoundError, match="does_not_exist.py"):
        adapter.evaluate(network_retries=3)
    assert eval_calls == 1
    adapter._evaluate_once = orig_eval_once  # type: ignore[method-assign]

    # Non-infeasible evaluators omitting 'result' fail fast during setup_task
    # instead of deferring a KeyError/TypeError until evaluate().
    with pytest.raises(ValueError, match="result"):
        adapter.setup_task(
            {
                "id": "no-result-single",
                "instruction": "Missing result",
                "config": [],
                "evaluator": {"func": "exact_match"},
            }
        )
    with pytest.raises(ValueError, match="result"):
        adapter.setup_task(
            {
                "id": "no-result-list",
                "instruction": "Missing result list",
                "config": [],
                "evaluator": {"func": ["exact_match", "exact_match"], "result": []},
            }
        )

    # Case-insensitive special actions (" wait ", " fail ", " done ") normalize
    # cleanly and match infeasible grading.
    adapter.setup_task(
        {
            "id": "inf-1",
            "instruction": "Impossible",
            "config": [],
            "evaluator": {"func": "infeasible"},
        }
    )
    assert adapter.evaluate() == 0.0
    wait_shot, wait_done, wait_cnt = adapter.step_actions([" wait "], pause=0.0)
    assert wait_shot == valid_png and wait_done is False and wait_cnt == 1
    assert controllers[0].actions[-1] == "WAIT"
    shot, done, count = adapter.step_actions([" fail "], pause=0.0)
    assert shot is None and done is True and count == 1
    assert controllers[0].actions[-1] == "FAIL"
    assert adapter.evaluate() == 1.0


# ---------------------------------------------------------------------------
# 3. OSWorldAgentEnv end-to-end over real EnvServer + EnvClient + MCP
# ---------------------------------------------------------------------------


def test_osworld_agent_env_server_client_mcp_and_non_recyclable_retry(
    tmp_path: Path,
) -> None:
    async def _run() -> None:
        shot1 = _make_png_bytes(32, 32, (10, 20, 30), min_size=1400)
        shot2 = _make_png_bytes(32, 32, (40, 50, 60), min_size=1400)
        loader, _ = _make_fake_osworld_loader([shot1, shot1, shot2], fail_setup_times=1)
        tracker: dict[str, Any] = {"started": [], "closed": []}

        class _TestOSWorldEnv(OSWorldAgentEnv):
            def __init__(self, cfg: Any = None) -> None:
                super().__init__(cfg=cfg, controller_loader=loader)

        vm_sb = _FakeServiceVMSandbox(tracker=tracker, root_dir=tmp_path)
        env_cfg = {
            "setup_sleep_s": 0.0,
            "eval_sleep_s": 0.0,
            "step_pause_s": 0.0,
            "screenshot_ready_timeout_s": 5.0,
        }
        async with EnvServer(
            _TestOSWorldEnv,
            num_envs=2,
            sandbox=vm_sb,
            env_cfg=env_cfg,
        ) as srv:
            async with EnvClient(srv.url) as client:
                # Attempt 1 fails setup -> ContainerSandbox is non-recyclable,
                # so Attempt 2 replaces container 0 with fresh container 1.
                with pytest.raises(Exception, match="SetupController.setup"):
                    await client.reset(options=_sample_task_spec(), timeout_s=30.0)
                assert len(tracker["started"]) == 1

                obs, info = await client.reset(
                    options=_sample_task_spec(), timeout_s=30.0
                )
                assert len(tracker["started"]) == 2
                assert tracker["started"][0] in tracker["closed"]
                assert obs["screenshot"] == shot1
                assert "api" in info["endpoints"]["vm"]
                assert client.mcp_url is not None
                tool_names = {t["name"] for t in client.tools}
                assert {"execute_actions", "get_screenshot"} <= tool_names

                # Step via direct binary msgpack EnvClient.step().
                step_obs, step_r, terminated, truncated, step_info = await client.step(
                    {"actions": ["pyautogui.click(10, 20)"], "pause": 0.0},
                    timeout_s=15.0,
                )
                assert step_r == 0.0
                assert terminated is False and truncated is False
                assert step_info["executed"] == 1
                assert step_obs["screenshot"] == shot2

                # Call MCP Streamable HTTP endpoint for get_screenshot & execute_actions.
                mcp_url = client.mcp_url

                def _post_mcp(body: dict[str, Any]) -> dict[str, Any]:
                    req = urllib.request.Request(
                        mcp_url,
                        data=json.dumps(body).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    opener = urllib.request.build_opener(
                        urllib.request.ProxyHandler({})
                    )
                    with opener.open(req, timeout=10.0) as resp:
                        return json.loads(resp.read().decode("utf-8"))

                mcp_shot = await asyncio.to_thread(
                    _post_mcp,
                    {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "tools/call",
                        "params": {"name": "get_screenshot", "arguments": {}},
                    },
                )
                img_block = mcp_shot["result"]["content"][0]
                assert img_block["type"] == "image"
                assert img_block["mimeType"] == "image/png"
                assert base64.b64decode(img_block["data"]) == shot2

                mcp_done = await asyncio.to_thread(
                    _post_mcp,
                    {
                        "jsonrpc": "2.0",
                        "id": 2,
                        "method": "tools/call",
                        "params": {
                            "name": "execute_actions",
                            "arguments": {"actions": ["DONE"], "pause": 0.0},
                        },
                    },
                )
                assert mcp_done["result"]["structuredContent"]["done"] is True

                # Tool-mode step() propagates terminated=True and structured info.
                tool_obs, tool_r, tool_term, tool_trunc, tool_info = await client.step(
                    {
                        "tool": "execute_actions",
                        "arguments": {"actions": ["DONE"], "pause": 0.0},
                    },
                    timeout_s=15.0,
                )
                assert tool_r == 0.0
                assert tool_term is True and tool_trunc is False
                assert tool_info == {
                    "tool": "execute_actions",
                    "done": True,
                    "executed": 1,
                }
                assert tool_obs.terminated is True
                assert tool_obs.info == {"done": True, "executed": 1}

                eval_res = await client.evaluate(timeout_s=15.0)
                assert eval_res.reward == 1.0
                assert eval_res.success is True
                assert "eval_time_s" in eval_res.info

            # Closing client retires the non-recyclable second VM container too.
            assert tracker["started"][1] in tracker["closed"]

    asyncio.run(_run())


def test_osworld_env_async_step_and_cancel_drains_setup_before_workdir_cleanup(
    tmp_path: Path,
) -> None:
    """Verify AgentEnv async step/async tool contract and EnvServer setup drain on cancel."""
    from rlinf.envs.agent_env import ToolResult, tool
    from rlinf.envs.serving import EnvClient, EnvServer

    async def _run() -> None:
        shot = _make_png_bytes(32, 32, (20, 40, 60), min_size=1400)
        loader, _ = _make_fake_osworld_loader([shot, shot, shot])
        events: list[str] = []
        setup_entered = threading.Event()
        release_setup = threading.Event()

        class _DeletingWorkdirSandbox(_FakeServiceVMSandbox):
            def clone(self) -> _DeletingWorkdirSandbox:
                return _DeletingWorkdirSandbox(
                    ports=dict(self.ports),
                    tracker=self._tracker,
                    root_dir=self._root_dir,
                )

            async def close(self) -> None:
                events.append("sandbox_closing")
                wd = self.workdir
                await super().close()
                if wd is not None and wd.exists():
                    shutil.rmtree(wd, ignore_errors=True)

        class _AsyncToolOSWorldEnv(OSWorldAgentEnv):
            def __init__(self, cfg: Any = None) -> None:
                super().__init__(cfg=cfg, controller_loader=loader)

            @tool(name="async_ping", description="Async tool test.")
            async def async_ping(self, tag: str) -> ToolResult:
                await asyncio.sleep(0)
                return ToolResult.text(
                    f"pong:{tag}",
                    terminated=True,
                    info={"tag": tag},
                )

        # 1. Direct Python AgentEnv contract: await env.step(...) supports both
        # sync OSWorld actions/tools and async @tool methods on subclasses.
        direct_sb = _DeletingWorkdirSandbox(root_dir=tmp_path / "direct")
        await direct_sb.start()
        direct_env = _AsyncToolOSWorldEnv(
            cfg={"setup_sleep_s": 0.0, "eval_sleep_s": 0.0, "step_pause_s": 0.0},
            sandboxes={"vm": direct_sb},
        )
        obs, _ = await direct_env.reset(options=_sample_task_spec())
        assert obs["screenshot"] == shot
        async_obs, _, async_term, _, async_info = await direct_env.step(
            {"tool": "async_ping", "arguments": {"tag": "ok"}}
        )
        assert isinstance(async_obs, ToolResult)
        assert async_obs.content[0]["text"] == "pong:ok"
        assert async_term is True
        assert async_info == {"tool": "async_ping", "tag": "ok"}

        done_obs, _, done_term, _, done_info = await direct_env.step(
            {
                "tool": "execute_actions",
                "arguments": {"actions": ["DONE"], "pause": 0.0},
            }
        )
        assert done_term is True
        assert done_info == {"tool": "execute_actions", "done": True, "executed": 1}
        assert done_obs.terminated is True
        direct_env.close()
        await direct_sb.close()
        events.clear()

        # 2. EnvServer cancellation drain: cancel_group() while setup() is blocked
        # must wait for setup()'s tracked worker thread to exit BEFORE closing
        # the env and deleting ContainerSandbox.workdir.
        created_envs: list[OSWorldAgentEnv] = []

        class _SlowSetupOSWorldEnv(_AsyncToolOSWorldEnv):
            def __init__(self, cfg: Any = None) -> None:
                super().__init__(cfg=cfg)
                created_envs.append(self)

            def setup(self, sample: dict[str, Any]) -> dict[str, Any]:
                events.append("setup_entered")
                setup_entered.set()
                # Wait until the test verifies sandbox_closing has NOT run yet.
                release_setup.wait(timeout=5.0)
                wd = self.sandboxes["vm"].workdir
                events.append(
                    f"setup_exiting_workdir_exists={bool(wd and wd.exists())}"
                )
                return super().setup(sample)

        vm_sb = _DeletingWorkdirSandbox(root_dir=tmp_path / "srv")
        async with EnvServer(
            _SlowSetupOSWorldEnv,
            num_envs=1,
            sandbox=vm_sb,
            env_cfg={"setup_sleep_s": 0.0, "eval_sleep_s": 0.0, "step_pause_s": 0.0},
        ) as srv:
            async with EnvClient(srv.url) as client:
                reset_task = asyncio.create_task(
                    client.reset(
                        options=_sample_task_spec(),
                        group_id="grp-cancel",
                        timeout_s=30.0,
                    )
                )
                assert await asyncio.to_thread(setup_entered.wait, 5.0)
                cancel_task = asyncio.create_task(client.cancel_group("grp-cancel"))
                # Give teardown time to reach wait_idle() while setup is blocked.
                await asyncio.sleep(0.15)
                assert "sandbox_closing" not in events
                release_setup.set()
                await cancel_task
                with pytest.raises(Exception):
                    await reset_task
            # Allow deferred teardown to finish and confirm order.
            await asyncio.sleep(0.05)

        assert "setup_exiting_workdir_exists=True" in events
        assert events.index("setup_exiting_workdir_exists=True") < events.index(
            "sandbox_closing"
        )
        assert created_envs and created_envs[0]._adapter is None

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 4. OSWorldTaskDataset tests
# ---------------------------------------------------------------------------


def test_osworld_task_dataset_proxy_and_domain_filtering(tmp_path: Path) -> None:
    examples_dir = tmp_path / "examples"
    (examples_dir / "os").mkdir(parents=True)
    (examples_dir / "chrome").mkdir(parents=True)

    (examples_dir / "os" / "t1.json").write_text(
        json.dumps({"id": "t1", "instruction": "List files", "proxy": False}),
        encoding="utf-8",
    )
    (examples_dir / "os" / "t2.json").write_text(
        json.dumps({"id": "t2", "instruction": "Need internet", "proxy": True}),
        encoding="utf-8",
    )
    (examples_dir / "chrome" / "t3.json").write_text(
        json.dumps({"id": "t3", "instruction": "Open bookmarks", "proxy": False}),
        encoding="utf-8",
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({"os": ["t1", "t2"], "chrome": ["t3"]}),
        encoding="utf-8",
    )

    cfg = OmegaConf.create({"data": {"max_prompt_length": 64}})
    tok = _SimpleTokenizer()

    ds_offline = OSWorldTaskDataset(
        manifest_path=str(manifest),
        examples_dir=str(examples_dir),
        config=cfg,
        tokenizer=tok,
        exclude_proxy=True,
    )
    assert len(ds_offline) == 2
    item0 = ds_offline[0]
    assert item0.prompt.shape == (64,)
    assert item0.meta == {"domain": "chrome", "task_id": "t3"}
    spec = json.loads(item0.answer)
    assert spec["task_config"]["id"] == "t3"

    ds_all = OSWorldTaskDataset(
        manifest_path=str(manifest),
        examples_dir=str(examples_dir),
        config=cfg,
        tokenizer=tok,
        exclude_proxy=False,
    )
    assert len(ds_all) == 3

    ds_os_only = OSWorldTaskDataset(
        manifest_path=str(manifest),
        examples_dir=str(examples_dir),
        config=cfg,
        tokenizer=tok,
        exclude_proxy=True,
        domains=["os"],
    )
    assert len(ds_os_only) == 1
    assert ds_os_only[0].meta["task_id"] == "t1"


# ---------------------------------------------------------------------------
# 5. OfficialOSWorldAgentFactory & OSWorldAgentLoopWorker over real EnvServer
# ---------------------------------------------------------------------------


class _StubOfficialAgent:
    """Mimics OSWorld ``mm_agents.qwen.QwenAgent`` without external dependencies."""

    scripted_outputs: list[Any] = []
    reset_calls: int = 0

    def __init__(
        self,
        model: str = "qwen",
        base_url: str = "",
        temperature: float = 0.0,
        top_p: float = 0.9,
        max_tokens: int = 1024,
        enable_thinking: bool = False,
        image_max: int = 20,
    ) -> None:
        self.model = model
        self.base_url = base_url
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.enable_thinking = enable_thinking
        self.image_max = image_max
        self.seen_obs: list[bytes] = []
        self._turn = 0

    def reset(self, _logger: Any = None) -> None:
        del _logger
        type(self).reset_calls += 1

    def predict(self, instruction: str, obs: dict[str, Any]) -> tuple[str, list[str]]:
        del instruction
        self.seen_obs.append(obs["screenshot"])
        item = type(self).scripted_outputs[self._turn]
        self._turn += 1
        if isinstance(item, BaseException):
            raise item
        return item


class _AgentWithoutPredict:
    """Stub class missing the required ``predict`` method."""


class _AgentWithRequiredArg:
    """Stub class requiring an explicit constructor argument."""

    def __init__(self, required_flag: str) -> None:
        self.required_flag = required_flag

    def predict(self, instruction: str, obs: dict[str, Any]) -> tuple[str, list[str]]:
        del instruction, obs
        return "", ["DONE"]


class _MroBaseAgent:
    """Base class without ``**kwargs`` mirroring upstream ``_QwenBaseAgent``."""

    def __init__(
        self,
        model: str = "qwen",
        base_url: str = "",
        api_key: str = "EMPTY",
        temperature: float = 0.0,
        top_p: float = 0.9,
        max_tokens: int = 1024,
        image_max: int = 20,
    ) -> None:
        self.model = model
        self.base_url = base_url
        self.api_key = api_key
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.image_max = image_max

    def predict(self, instruction: str, obs: dict[str, Any]) -> tuple[str, list[str]]:
        del instruction, obs
        return "", ["DONE"]


class _MroChildAgent(_MroBaseAgent):
    """Subclass forwarding ``**kwargs`` mirroring upstream ``QwenAgent``."""

    def __init__(
        self,
        *args: Any,
        enable_thinking: bool = False,
        observation_type: str = "screenshot",
        **kwargs: Any,
    ) -> None:
        self.enable_thinking = enable_thinking
        self.observation_type = observation_type
        super().__init__(*args, **kwargs)


class _CallLlmStubAgent(_StubOfficialAgent):
    """Stub official agent exposing ``call_llm(payload, model)`` for client binding tests."""

    def call_llm(self, payload: dict[str, Any], model: str) -> str:
        del payload, model
        raise AssertionError("Expected _bind_rlinf_openai_client to replace call_llm")


def _make_osworld_worker(
    env_endpoint: str,
    *,
    max_turns: int = 5,
    env_setup_retries: int = 2,
    env_allocate_timeout_s: float = 5.0,
) -> OSWorldAgentLoopWorker:
    import contextvars
    import weakref

    worker = OSWorldAgentLoopWorker.__new__(OSWorldAgentLoopWorker)
    worker.cfg = OmegaConf.create({})
    worker.env_endpoint = env_endpoint
    worker._env_root_clients = weakref.WeakKeyDictionary()
    worker._group_env_targets = {}
    worker._agentloop_task = None
    worker._group_id_binding = contextvars.ContextVar(
        "test_osworld_group_id", default=None
    )
    worker.max_turns = max_turns
    worker.max_consecutive_parse_errors = 3
    worker.step_pause_s = 0.0
    worker.env_reset_timeout_s = 30.0
    worker.env_step_timeout_s = 15.0
    worker.env_evaluate_timeout_s = 15.0
    worker.env_allocate_timeout_s = env_allocate_timeout_s
    worker.env_setup_retries = env_setup_retries
    worker._predict_max_workers = 4
    worker._predict_executor = None
    worker.agent_factory = OfficialOSWorldAgentFactory(
        agent_class_spec=f"{__name__}:_StubOfficialAgent",
        official_agent_repo=None,
        model_name="Qwen3.5-4B",
        temperature=1.0,
        top_p=0.95,
        max_tokens=2048,
        enable_thinking=False,
        timeout_s=60.0,
        keepalive_timeout_s=4.0,
        default_agent_kwargs={"image_max": 20},
        wrap_call_llm=False,
    )
    worker.session_proxy = types.SimpleNamespace(
        keepalive_timeout_s=4.0,
        endpoints=(types.SimpleNamespace(request_timeout_s=120.0),),
        session_base_url=lambda gid, sid: f"http://127.0.0.1:18200/sessions/{sid}/v1",
    )
    worker.log_info = lambda *_a, **_kw: None
    worker.log_warning = lambda *_a, **_kw: None
    return worker


def test_official_agent_factory_and_worker_config_validation() -> None:
    _StubOfficialAgent.reset_calls = 0
    factory = OfficialOSWorldAgentFactory(
        agent_class_spec=f"{__name__}:_StubOfficialAgent",
        official_agent_repo=None,
        model_name="Qwen3.5-4B",
        temperature=1.0,
        top_p=0.95,
        max_tokens=2048,
        enable_thinking=False,
        timeout_s=30.0,
        default_agent_kwargs={"image_max": 12, "history_n": 100},
        wrap_call_llm=False,
    )
    agent, close_fn = factory.create("http://127.0.0.1:18200/sessions/s1/v1")
    assert isinstance(agent, _StubOfficialAgent)
    assert agent.image_max == 12
    assert _StubOfficialAgent.reset_calls == 1
    assert close_fn is None

    common_kwargs = {
        "official_agent_repo": None,
        "model_name": "Qwen3.5-4B",
        "temperature": 1.0,
        "top_p": 0.95,
        "max_tokens": 2048,
        "enable_thinking": False,
        "timeout_s": 30.0,
        "wrap_call_llm": False,
    }
    with pytest.raises(ValueError, match="module.path:ClassName"):
        OfficialOSWorldAgentFactory(agent_class_spec="unknown_alias", **common_kwargs)
    with pytest.raises(FileNotFoundError, match="official_agent_repo"):
        OfficialOSWorldAgentFactory(
            agent_class_spec=f"{__name__}:_StubOfficialAgent",
            official_agent_repo="/nonexistent/path/to/OSWorld",
            **{k: v for k, v in common_kwargs.items() if k != "official_agent_repo"},
        )
    with pytest.raises(TypeError, match="predict"):
        OfficialOSWorldAgentFactory(
            agent_class_spec=f"{__name__}:_AgentWithoutPredict", **common_kwargs
        )
    with pytest.raises(ValueError, match="img_max"):
        OfficialOSWorldAgentFactory(
            agent_class_spec=f"{__name__}:_StubOfficialAgent",
            explicit_agent_kwargs={"img_max": 12},
            **common_kwargs,
        )
    with pytest.raises(ValueError, match="required_flag"):
        OfficialOSWorldAgentFactory(
            agent_class_spec=f"{__name__}:_AgentWithRequiredArg", **common_kwargs
        )

    assert "qwen" in OfficialOSWorldAgentFactory.AGENT_CLASS_ALIASES
    assert "qwen3vl" not in OfficialOSWorldAgentFactory.AGENT_CLASS_ALIASES

    # Subclass forwarding **kwargs into a closed base __init__ (like QwenAgent)
    # still rejects typo kwargs at startup and instantiates valid kwargs cleanly.
    mro_factory = OfficialOSWorldAgentFactory(
        agent_class_spec=f"{__name__}:_MroChildAgent",
        explicit_agent_kwargs={"image_max": 10, "observation_type": "screenshot"},
        **common_kwargs,
    )
    mro_agent, _ = mro_factory.create("http://127.0.0.1:18200/sessions/mro/v1")
    assert mro_agent.image_max == 10
    assert mro_agent.observation_type == "screenshot"

    with pytest.raises(ValueError, match="typo_param"):
        OfficialOSWorldAgentFactory(
            agent_class_spec=f"{__name__}:_MroChildAgent",
            explicit_agent_kwargs={"typo_param": 1},
            **common_kwargs,
        )

    for forbidden_key in ("temperature", "top_p", "top_k"):
        with pytest.raises(ValueError, match="sampling parameter"):
            OfficialOSWorldAgentFactory(
                agent_class_spec=f"{__name__}:_StubOfficialAgent",
                explicit_agent_kwargs={forbidden_key: 0.5},
                **common_kwargs,
            )

    def _base_cfg() -> Any:
        return OmegaConf.create(
            {
                "runner": {"async_mode": True},
                "session_server": {"enable": True, "generate_timeout_s": 60.0},
                "agentloop": {
                    "agent_class": f"{__name__}:_StubOfficialAgent",
                    "official_agent_repo": None,
                    "max_turns": 10,
                    "max_consecutive_parse_errors": 3,
                    "enable_thinking": False,
                    "agent_kwargs": {"image_max": 16},
                },
                "env": {"train": {"env_type": "osworld"}},
                "rollout": {"model": {"model_path": "/models/Qwen3.5-4B"}},
                "algorithm": {
                    "sampling_params": {
                        "do_sample": True,
                        "temperature": 1.0,
                        "top_p": 0.95,
                        "max_new_tokens": 1024,
                    }
                },
            }
        )

    assert (
        OSWorldAgentLoopWorker.validate_osworld_cfg(_base_cfg()).agent_cls
        is _StubOfficialAgent
    )

    # rollout.sampling_params takes precedence over algorithm.sampling_params,
    # and do_sample=False maps to temperature=0.0.
    cfg_rollout_sp = _base_cfg()
    cfg_rollout_sp.rollout.sampling_params = {
        "do_sample": False,
        "temperature": 0.7,
        "top_p": 0.8,
        "max_new_tokens": 512,
    }
    factory_rollout_sp = OSWorldAgentLoopWorker.validate_osworld_cfg(cfg_rollout_sp)
    assert factory_rollout_sp.temperature == 0.0
    assert factory_rollout_sp.max_tokens == 512

    cfg_sync_runner = _base_cfg()
    cfg_sync_runner.runner.async_mode = False
    with pytest.raises(ValueError, match="runner.async_mode=True"):
        OSWorldAgentLoopWorker.validate_osworld_cfg(cfg_sync_runner)

    cfg_multi_ep = _base_cfg()
    cfg_multi_ep.env.train = {
        "endpoint": ["http://10.0.0.1:18080", "http://10.0.0.2:18080"]
    }
    assert (
        OSWorldAgentLoopWorker.validate_osworld_cfg(cfg_multi_ep).agent_cls
        is _StubOfficialAgent
    )

    cfg_no_env = _base_cfg()
    cfg_no_env.env = None
    with pytest.raises(ValueError, match="env.train"):
        OSWorldAgentLoopWorker.validate_osworld_cfg(cfg_no_env)

    cfg_bad_ep = _base_cfg()
    cfg_bad_ep.env.train = {"endpoint": "127.0.0.1:18080"}
    with pytest.raises(ValueError, match="http://"):
        OSWorldAgentLoopWorker.validate_osworld_cfg(cfg_bad_ep)

    cfg_no_ss = _base_cfg()
    cfg_no_ss.session_server.enable = False
    with pytest.raises(ValueError, match="session_server.enable=True"):
        OSWorldAgentLoopWorker.validate_osworld_cfg(cfg_no_ss)


def test_osworld_worker_e2e_against_env_server_with_409_backoff_and_setup_retry(
    tmp_path: Path,
) -> None:
    async def _run() -> None:
        shot1 = _make_png_bytes(32, 32, (11, 22, 33), min_size=1400)
        shot2 = _make_png_bytes(32, 32, (44, 55, 66), min_size=1400)
        loader, _ = _make_fake_osworld_loader([shot1, shot1, shot2], fail_setup_times=1)
        tracker: dict[str, Any] = {"started": [], "closed": []}

        class _TestOSWorldEnv(OSWorldAgentEnv):
            def __init__(self, cfg: Any = None) -> None:
                super().__init__(cfg=cfg, controller_loader=loader)

        vm_sb = _FakeServiceVMSandbox(tracker=tracker, root_dir=tmp_path)
        env_cfg = {
            "setup_sleep_s": 0.0,
            "eval_sleep_s": 0.0,
            "step_pause_s": 0.0,
        }
        # num_envs=1 so occupying it forces HTTP 409 backoff on the worker!
        async with EnvServer(
            _TestOSWorldEnv,
            num_envs=1,
            sandbox=vm_sb,
            env_cfg=env_cfg,
        ) as srv:
            blocker = EnvClient(srv.url)
            await blocker.allocate(group_id=999)

            worker = _make_osworld_worker(
                srv.url, max_turns=5, env_setup_retries=2, env_allocate_timeout_s=5.0
            )
            _StubOfficialAgent.scripted_outputs = [
                ("Action: click", ["pyautogui.click(10, 20)"]),
                ("Action: done", ["DONE"]),
            ]
            created_agents: list[_StubOfficialAgent] = []
            closed_http: list[bool] = []

            def _build_stub(base_url: str):
                ag = _StubOfficialAgent(base_url=base_url)
                created_agents.append(ag)
                return ag, lambda: closed_http.append(True)

            worker._build_agent = _build_stub

            async def _release_blocker_soon() -> None:
                await asyncio.sleep(0.15)
                await blocker.close()

            releaser = asyncio.create_task(_release_blocker_soon())
            binding = SessionBinding(group_id=7, traj_index=0, session_id="s-osw-ok")
            tok = worker._group_id_binding.set(binding.group_id)
            try:
                out, close_fields, reward = await worker.run_session_trajectory(
                    binding, [1], json.dumps(_sample_task_spec())
                )
            finally:
                worker._group_id_binding.reset(tok)
                await releaser
                await worker.aclose_env_clients()

            assert out is None
            assert reward == 1.0
            assert close_fields == {
                "is_end": {1: True},
                "extra_fields_train": {"idx_to_sub_traj": [0, 0]},
            }
            assert created_agents[0].seen_obs == [shot1, shot2]
            assert closed_http == [True]
            # Attempt 1 container failed setup and was closed; attempt 2 succeeded and closed on exit.
            assert len(tracker["started"]) == 2
            assert set(tracker["started"]) == set(tracker["closed"])

    asyncio.run(_run())


def test_osworld_worker_error_paths_parse_limit_and_group_cancel(
    tmp_path: Path,
) -> None:
    async def _run() -> None:
        shot = _make_png_bytes(32, 32, (5, 10, 15), min_size=1400)
        loader, _ = _make_fake_osworld_loader([shot, shot, shot])
        tracker: dict[str, Any] = {"started": [], "closed": []}

        class _TestOSWorldEnv(OSWorldAgentEnv):
            def __init__(self, cfg: Any = None) -> None:
                super().__init__(cfg=cfg, controller_loader=loader)

        vm_sb = _FakeServiceVMSandbox(tracker=tracker, root_dir=tmp_path)
        env_cfg = {"setup_sleep_s": 0.0, "eval_sleep_s": 0.0, "step_pause_s": 0.0}
        async with EnvServer(
            _TestOSWorldEnv,
            num_envs=2,
            sandbox=vm_sb,
            env_cfg=env_cfg,
        ) as srv:
            # 1. 410, 5xx, and turn-0 context_length_exceeded all discard cleanly.
            for exc_obj, expected_match in (
                (SessionDiscardedError("group_discarded"), "group_discarded"),
                (_TransientGenerationError("HTTP 500"), "osworld_chat_transient_error"),
                (_ContextLengthExceededError("too long"), "context_length_exceeded"),
            ):
                worker = _make_osworld_worker(srv.url, max_turns=5)
                _StubOfficialAgent.scripted_outputs = [exc_obj]
                worker._build_agent = lambda base_url: (
                    _StubOfficialAgent(base_url=base_url),
                    lambda: None,
                )
                binding = SessionBinding(group_id=8, traj_index=0, session_id="s-err")
                try:
                    with pytest.raises(GroupDiscarded, match=expected_match):
                        await worker.run_session_trajectory(
                            binding, [1], json.dumps(_sample_task_spec())
                        )
                finally:
                    await worker.aclose_env_clients()

            # 2. context_length_exceeded on turn 2 finishes cleanly and scores turn 1.
            worker = _make_osworld_worker(srv.url, max_turns=5)
            _StubOfficialAgent.scripted_outputs = [
                ("Action: wait", ["WAIT"]),
                _ContextLengthExceededError("prompt too long"),
            ]
            worker._build_agent = lambda base_url: (
                _StubOfficialAgent(base_url=base_url),
                lambda: None,
            )
            binding = SessionBinding(group_id=9, traj_index=0, session_id="s-ctx2")
            try:
                _, close_fields, reward = await worker.run_session_trajectory(
                    binding, [1], json.dumps(_sample_task_spec())
                )
            finally:
                await worker.aclose_env_clients()
            assert reward == 1.0
            assert close_fields == {
                "is_end": {0: False},
                "extra_fields_train": {"idx_to_sub_traj": [0]},
            }

            # 3. Consecutive parse errors hit cap and return reward=0.0 without evaluate().
            worker = _make_osworld_worker(srv.url, max_turns=5)
            worker.max_consecutive_parse_errors = 2
            _StubOfficialAgent.scripted_outputs = [("bad1", []), ("bad2", [])]
            worker._build_agent = lambda base_url: (
                _StubOfficialAgent(base_url=base_url),
                lambda: None,
            )
            binding = SessionBinding(group_id=10, traj_index=0, session_id="s-parse")
            try:
                _, close_fields, reward = await worker.run_session_trajectory(
                    binding, [1], json.dumps(_sample_task_spec())
                )
            finally:
                await worker.aclose_env_clients()
            assert reward == 0.0
            assert close_fields["is_end"] == {1: False}

            # 4. Group cancellation via EnvClient.cancel_group() retires active group VMs.
            c1 = EnvClient(srv.url, default_group_id=42)
            c2 = EnvClient(srv.url, default_group_id=42)
            try:
                await c1.reset(options=_sample_task_spec(), timeout_s=15.0)
                await c2.reset(options=_sample_task_spec(), timeout_s=15.0)
                cancelled = await c1.cancel_group(42)
                assert cancelled == 2
            finally:
                await c1.close()
                await c2.close()

            # All started non-recyclable VMs were released and closed cleanly.
            assert len(tracker["started"]) == len(tracker["closed"])

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 6. Optional real Qwen3.5-4B + Official OSWorld QwenAgent TITO & Folding Test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("enable_thinking", [False, True])
def test_qwen35_official_agent_chat_completions_tito_and_folding(
    enable_thinking: bool,
) -> None:
    """Verify exact token-ID, image_spans, and folding on real Qwen3.5-4B + QwenAgent."""
    model_dir = os.environ.get("RLINF_TEST_QWEN35_MODEL_DIR", "")
    osworld_repo = os.environ.get("RLINF_TEST_OSWORLD_REPO", "")
    if not os.path.isdir(model_dir) or not os.path.isdir(osworld_repo):
        pytest.skip("Local Qwen3.5-4B checkpoint or OSWorld repo not available.")
    try:
        import sglang  # noqa: F401
        from transformers import AutoProcessor
    except ImportError:
        pytest.skip("transformers or sglang not installed in this environment.")

    from rlinf.agents.tokenization.agentic_tokenizer import get_agentic_tokenizer
    from rlinf.utils.multimodal import build_image_token_estimator
    from rlinf.workers.rollout.session_server.chat_completions import (
        ChatCompletions,
        ChatConversation,
    )
    from rlinf.workers.rollout.session_server.turns import new_turn_record

    processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=False)
    tokenizer = processor.tokenizer
    agentic_tok = get_agentic_tokenizer(
        tokenizer,
        "qwen35",
        chat_template_kwargs={"enable_thinking": enable_thinking},
    )
    chat_entry = ChatCompletions(agentic_tok, "Qwen3.5-4B")
    estimator = build_image_token_estimator(processor)
    assert estimator is not None

    shots = [
        _make_png_bytes(320, 192, (255, 0, 0)),
        _make_png_bytes(320, 192, (0, 255, 0)),
        _make_png_bytes(320, 192, (0, 0, 255)),
        _make_png_bytes(320, 192, (255, 255, 0)),
    ]
    if enable_thinking:
        scripted_raw_texts = [
            "Look at screen 1.\n</think>\n\nAction: wait 1\n<tool_call>\n<function=computer_use>\n<parameter=action>\nwait\n</parameter>\n<parameter=time>\n1\n</parameter>\n</function>\n</tool_call>",
            "Look at screen 2.\n</think>\n\nAction: wait 2\n<tool_call>\n<function=computer_use>\n<parameter=action>\nwait\n</parameter>\n<parameter=time>\n2\n</parameter>\n</function>\n</tool_call>",
            "Look at screen 3.\n</think>\n\nAction: wait 3\n<tool_call>\n<function=computer_use>\n<parameter=action>\nwait\n</parameter>\n<parameter=time>\n3\n</parameter>\n</function>\n</tool_call>",
            "Done.\n</think>\n\nAction: finish\n<tool_call>\n<function=computer_use>\n<parameter=action>\nterminate\n</parameter>\n<parameter=status>\nsuccess\n</parameter>\n</function>\n</tool_call>",
        ]
    else:
        scripted_raw_texts = [
            "Action: wait 1\n<tool_call>\n<function=computer_use>\n<parameter=action>\nwait\n</parameter>\n<parameter=time>\n1\n</parameter>\n</function>\n</tool_call>",
            "Action: wait 2\n<tool_call>\n<function=computer_use>\n<parameter=action>\nwait\n</parameter>\n<parameter=time>\n2\n</parameter>\n</function>\n</tool_call>",
            "Action: wait 3\n<tool_call>\n<function=computer_use>\n<parameter=action>\nwait\n</parameter>\n<parameter=time>\n3\n</parameter>\n</function>\n</tool_call>",
            "Action: finish\n<tool_call>\n<function=computer_use>\n<parameter=action>\nterminate\n</parameter>\n<parameter=status>\nsuccess\n</parameter>\n</function>\n</tool_call>",
        ]
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    image_pad_id = tokenizer.convert_tokens_to_ids("<|image_pad|>")
    scripted_output_ids = [
        tokenizer.encode(text, add_special_tokens=False) + [im_end_id]
        for text in scripted_raw_texts
    ]

    factory = OfficialOSWorldAgentFactory(
        agent_class_spec="mm_agents.qwen:QwenAgent",
        official_agent_repo=osworld_repo,
        model_name="Qwen3.5-4B",
        temperature=1.0,
        top_p=0.95,
        max_tokens=2048,
        enable_thinking=enable_thinking,
        timeout_s=30.0,
        keepalive_timeout_s=5.0,
        explicit_agent_kwargs={
            "image_max": 2,
            "fold_size": 1,
            "coordinate_type": "relative",
        },
        wrap_call_llm=False,
    )
    agent, close_fn = factory.create("http://127.0.0.1:18200/sessions/osw-parity/v1")
    records: list[tuple[list[int], list[str], list[bytes]]] = []
    continues: list[Any] = []
    full_fresh_ids: list[list[int]] = []
    conv: ChatConversation | None = None
    last_input: list[int] | None = None
    last_output: list[int] | None = None
    last_hashes: list[str] | None = None

    def fake_call_llm(_self: Any, payload: dict[str, Any], _model: str) -> str:
        nonlocal conv, last_input, last_output, last_hashes
        idx = len(records)
        rendered = chat_entry.render(
            conv,
            (last_input or []) + (last_output or []),
            payload["messages"],
            payload.get("tools"),
        )
        fresh = chat_entry.render(None, [], payload["messages"], payload.get("tools"))
        full_fresh_ids.append(list(fresh.input_ids))
        rec = new_turn_record(
            rendered.input_ids,
            last_input,
            last_output,
            None,
            image_hashes=rendered.image_hashes,
            previous_image_hashes=last_hashes,
        )
        continues.append(rec.continues_prev)
        records.append(
            (
                list(rendered.input_ids),
                list(rendered.image_hashes or []),
                list(rendered.image_bytes),
            )
        )
        out_ids = list(scripted_output_ids[idx])
        decoded = chat_entry.decode_output(out_ids, matched_stop=im_end_id)
        parsed = chat_entry.parse(decoded, rendered.input_ids, None, "auto")
        conv = ChatConversation(
            messages=[*rendered.messages, parsed.message],
            tools=None,
            checkpoint=None,
            image_hashes=rendered.image_hashes,
        )
        last_input = list(rendered.input_ids)
        last_output = out_ids
        last_hashes = rendered.image_hashes
        msg = parsed.message
        reasoning = (msg.get("reasoning_content") or "").strip()
        content = msg.get("content") or ""
        if reasoning:
            return f"<think>\n{reasoning}\n</think>\n\n{content.lstrip()}"
        return content

    agent.call_llm = types.MethodType(fake_call_llm, agent)
    try:
        for shot in shots:
            agent.predict("Open terminal", {"screenshot": shot})
    finally:
        if close_fn is not None:
            close_fn()

    assert len(records) == 4
    assert continues == [None, None, False, False]
    assert [len(hashes) for _, hashes, _ in records] == [1, 2, 2, 2]
    turn0_prefix = records[0][0] + scripted_output_ids[0]
    assert records[1][0][: len(turn0_prefix)] == turn0_prefix
    for turn_idx, ((ids, hashes, imgs), fresh_ids) in enumerate(
        zip(records, full_fresh_ids)
    ):
        assert ids == fresh_ids, (
            f"enable_thinking={enable_thinking} turn {turn_idx} TITO vs fresh mismatch"
        )
        assert len(hashes) == len(imgs)
        assert ids.count(image_pad_id) == len(imgs)
        for raw_img in imgs:
            assert estimator(raw_img) > 0


# ---------------------------------------------------------------------------
# 7. CLI Catalog Discovery & SGLang 0.5.22 Presharded TP-Size Compat Tests
# ---------------------------------------------------------------------------


def test_osworld_cli_catalog_discovery_excludes_env_server_yaml() -> None:
    from rlinf.cli.catalog import RecipeCatalog, RecipeMode

    repo_root = Path(__file__).resolve().parents[2]
    catalog = RecipeCatalog(repo_root)

    spec_1n = catalog.resolve(
        "osworld/train_qwen3_5_4b_osworld_async", RecipeMode.TRAIN
    )
    assert spec_1n.runner == "agent/osworld"
    assert spec_1n.entry_script == repo_root / "examples/agent/osworld/train_osworld.py"

    spec_2n = catalog.resolve(
        "osworld/train_qwen3_5_4b_osworld_2node_async", RecipeMode.TRAIN
    )
    assert spec_2n.runner == "agent/osworld"

    osworld_train_names = {
        spec.name
        for spec in catalog.discover()
        if spec.runner == "agent/osworld" and spec.mode == RecipeMode.TRAIN
    }
    assert "osworld_env_server" not in osworld_train_names
    assert {
        "train_qwen3_5_4b_osworld_async",
        "train_qwen3_5_4b_osworld_2node_async",
    } <= osworld_train_names


def test_bind_rlinf_openai_client_protocol_errors_rollback_and_deferred_close() -> None:
    """Exercise real OpenAI + httpx.Client binding against a local HTTP stub server."""
    pytest.importorskip("openai")
    pytest.importorskip("httpx")
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    received_bodies: list[dict[str, Any]] = []
    slow_started = threading.Event()
    slow_release = threading.Event()
    scripted_responses: list[tuple[int, dict[str, Any] | str]] = [
        # 1. Normal response with reasoning_content + content.
        (
            200,
            {
                "id": "cmpl-1",
                "object": "chat.completion",
                "created": 0,
                "model": "Qwen3.5-4B",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "Action: wait",
                            "reasoning_content": "Inspect screen",
                        },
                        "finish_reason": "stop",
                    }
                ],
            },
        ),
        # 2. Pre-rollback HTTP 400 on a same-request retry (even with tools=[]
        # vs None) must NOT decrement client trained_turn_count.
        (
            400,
            {"error": {"message": "temporary bad request", "code": "invalid_request"}},
        ),
        # 3. Same-request retry succeeds (Session Server rolls back turn 0).
        (
            200,
            {
                "id": "cmpl-2",
                "object": "chat.completion",
                "created": 0,
                "model": "Qwen3.5-4B",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Action: click"},
                        "finish_reason": "stop",
                    }
                ],
            },
        ),
        # 4. HTTP 400 context_length_exceeded -> _ContextLengthExceededError.
        (
            400,
            {"error": {"message": "too long", "code": "context_length_exceeded"}},
        ),
        # 5. HTTP 410 -> SessionDiscardedError.
        (410, {"error": {"message": "group discarded"}}),
        # 6. HTTP 503 -> _TransientGenerationError.
        (503, {"error": {"message": "engine unavailable"}}),
        # 7. Slow response to test thread-safe deferred close while in flight.
        (
            200,
            {
                "id": "cmpl-slow",
                "object": "chat.completion",
                "created": 0,
                "model": "Qwen3.5-4B",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "slow ok"},
                        "finish_reason": "stop",
                    }
                ],
            },
        ),
        # 8. Drop socket mid-response -> APIConnectionError -> _TransientGenerationError.
        (0, "drop"),
        # 9. Sleep longer than client timeout -> APITimeoutError -> _TransientGenerationError.
        (0, "timeout"),
    ]
    response_idx = 0
    idx_lock = threading.Lock()

    class _StubHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            del format, args

        def do_POST(self) -> None:
            nonlocal response_idx
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            received_bodies.append(json.loads(raw.decode("utf-8")))
            with idx_lock:
                status, payload = scripted_responses[response_idx]
                call_num = response_idx
                response_idx += 1

            if call_num == 6:
                slow_started.set()
                slow_release.wait(timeout=5.0)
            if payload == "drop":
                self.connection.close()
                return
            if payload == "timeout":
                slow_release.wait(timeout=2.5)
                return

            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _StubHandler)
    port = server.server_address[1]
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()
    try:
        factory = OfficialOSWorldAgentFactory(
            agent_class_spec=f"{__name__}:_CallLlmStubAgent",
            official_agent_repo=None,
            model_name="Qwen3.5-4B",
            temperature=0.7,
            top_p=0.9,
            max_tokens=256,
            enable_thinking=True,
            timeout_s=5.0,
            keepalive_timeout_s=4.0,
            wrap_call_llm=True,
        )
        base_url = f"http://127.0.0.1:{port}/sessions/s1/v1"
        agent, handle = factory.create(base_url, timeout_s=5.0)
        assert handle is not None
        try:
            msg_payload = {
                "messages": [{"role": "user", "content": "turn 1"}],
                "temperature": 0.3,
                "top_p": 0.5,
                "extra_body": {
                    "top_k": 50,
                    "top_p": 0.5,
                    "temperature": 0.2,
                    "custom_hint": "keep",
                },
            }
            out1 = agent.call_llm(msg_payload, "Qwen3.5-4B")
            assert out1 == "<think>\nInspect screen\n</think>\n\nAction: wait"
            # Sampling params must be stripped from both top-level and extra_body,
            # while non-sampling extra_body keys pass through.
            assert "temperature" not in received_bodies[0]
            assert "top_p" not in received_bodies[0]
            assert "top_k" not in received_bodies[0]
            assert received_bodies[0].get("custom_hint") == "keep"
            assert handle.trained_turn_count == 1
            assert handle.last_committed_turn_index == 0

            # Pre-rollback HTTP 400 on an identical retry (with tools=[] matching
            # tools=None) must leave trained_turn_count unchanged.
            from openai import BadRequestError

            retry_payload = {
                "messages": [{"role": "user", "content": "turn 1"}],
                "tools": [],
                "extra_body": {"top_k": 40},
            }
            assert handle.fingerprint_request(
                msg_payload["messages"], None
            ) == handle.fingerprint_request(retry_payload["messages"], [])
            with pytest.raises(BadRequestError):
                agent.call_llm(retry_payload, "Qwen3.5-4B")
            assert "top_k" not in received_bodies[1]
            assert handle.trained_turn_count == 1
            assert handle.last_committed_turn_index == 0

            # Repeating identical messages with HTTP 200 mirrors rollback accounting.
            out2 = agent.call_llm(retry_payload, "Qwen3.5-4B")
            assert out2 == "Action: click"
            assert handle.trained_turn_count == 1
            assert handle.last_committed_turn_index == 1

            next_payload = {"messages": [{"role": "user", "content": "turn 2"}]}
            with pytest.raises(_ContextLengthExceededError):
                agent.call_llm(next_payload, "Qwen3.5-4B")
            with pytest.raises(SessionDiscardedError):
                agent.call_llm(next_payload, "Qwen3.5-4B")
            with pytest.raises(_TransientGenerationError):
                agent.call_llm(next_payload, "Qwen3.5-4B")

            # Deferred close: calling handle() while a request is in flight lets the
            # worker thread finish cleanly before closing httpx.Client.
            result_box: list[Any] = []

            def _run_slow() -> None:
                result_box.append(
                    agent.call_llm(
                        {"messages": [{"role": "user", "content": "slow"}]},
                        "Qwen3.5-4B",
                    )
                )

            req_thread = threading.Thread(target=_run_slow)
            req_thread.start()
            assert slow_started.wait(timeout=5.0)
            handle()
            assert handle._closed is False
            slow_release.set()
            req_thread.join(timeout=5.0)
            assert result_box == ["slow ok"]
            assert handle._closed is True
            with pytest.raises(SessionDiscardedError):
                agent.call_llm(next_payload, "Qwen3.5-4B")
        finally:
            handle()

        # Connection drop & timeout map to _TransientGenerationError (discard one group).
        agent2, handle2 = factory.create(base_url, timeout_s=1.0)
        assert handle2 is not None
        try:
            with pytest.raises(_TransientGenerationError):
                agent2.call_llm(
                    {"messages": [{"role": "user", "content": "drop"}]}, "Qwen3.5-4B"
                )
            slow_release.clear()
            with pytest.raises(_TransientGenerationError):
                agent2.call_llm(
                    {"messages": [{"role": "user", "content": "timeout"}]}, "Qwen3.5-4B"
                )
        finally:
            slow_release.set()
            handle2()
        # Trailing slashes on rollout.model.model_path must not produce empty model_name.
        trailing_cfg = OmegaConf.create(
            {
                "rollout": {
                    "model": {"model_path": "./Qwen3.5-4B/"},
                    "sampling_params": {
                        "do_sample": True,
                        "temperature": 0.7,
                        "top_p": 0.9,
                        "max_new_tokens": 1024,
                    },
                },
                "algorithm": {"sampling_params": {}},
                "agentloop": {
                    "agent_class": f"{__name__}:_CallLlmStubAgent",
                    "enable_thinking": False,
                },
                "session_server": {"generate_timeout_s": 60.0},
            }
        )
        assert OfficialOSWorldAgentFactory.from_cfg(trailing_cfg).model_name == (
            "Qwen3.5-4B"
        )
        trailing_cfg.rollout.model.model_path = "/"
        assert OfficialOSWorldAgentFactory.from_cfg(trailing_cfg).model_name == "policy"
    finally:
        slow_release.set()
        server.shutdown()
        server.server_close()


def test_patch_sglang_presharded_weights_supports_tp_size_and_tp_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Qwen3.5 presharded packed loader works with SGLang 0.5.12 (tp_size) and 0.5.22 (tp_group)."""
    torch = pytest.importorskip("torch")
    import importlib
    import logging

    class _FakeQKV(torch.nn.Module):
        pass

    class _FakeLinear(torch.nn.Module):
        def __init__(
            self,
            *,
            tp_size: int | None = None,
            world_size: int | None = None,
            explicit_none_tp_group: bool = False,
        ):
            super().__init__()
            self.use_presharded_weights = True
            self.output_sizes = [8, 4, 4]
            if tp_size is not None:
                self.tp_size = tp_size
            if explicit_none_tp_group:
                self.tp_group = None
            elif world_size is not None:
                self.tp_group = types.SimpleNamespace(world_size=world_size)
            self.loaded_chunks: list[tuple[int, int]] = []
            self.weight = torch.nn.Parameter(torch.zeros(8, 2))
            self.weight.output_dim = 0

            def _orig_loader(_param: Any, chunk: torch.Tensor, shard_id: int) -> None:
                self.loaded_chunks.append((shard_id, int(chunk.shape[0])))

            self.weight.weight_loader = _orig_loader

    class _FakeDeltaNet(torch.nn.Module):
        def __init__(self, linear: _FakeLinear) -> None:
            super().__init__()
            self.in_proj_qkvz = linear
            self.A_log = torch.nn.Parameter(torch.zeros(2))
            self.dt_bias = torch.nn.Parameter(torch.zeros(2))
            self.conv1d = types.SimpleNamespace(
                weight=torch.nn.Parameter(torch.zeros(2))
            )
            for p in (self.A_log, self.dt_bias, self.conv1d.weight):
                p.weight_loader = lambda _param, _w: None

    fake_linear_mod = types.ModuleType("sglang.srt.layers.linear")
    fake_linear_mod.QKVParallelLinear = _FakeQKV
    fake_utils_mod = types.ModuleType("sglang.srt.model_loader.weight_utils")
    fake_utils_mod.default_weight_loader = lambda _p, _w: None
    fake_qwen_mod = types.ModuleType("sglang.srt.models.qwen3_5")
    fake_qwen_mod.Qwen3_5GatedDeltaNet = _FakeDeltaNet
    fake_io_mod = types.ModuleType("sglang.srt.managers.io_struct")
    fake_io_mod.ReleaseMemoryOccupationReqInput = object
    fake_io_mod.ResumeMemoryOccupationReqInput = object
    fake_sched_mod = types.ModuleType("sglang.srt.managers.scheduler")
    fake_sched_mod.Scheduler = type("_StubSGLangScheduler", (), {})
    fake_sched_mod.logger = logging.getLogger("test.sglang.scheduler")
    fake_sched_mod.run_scheduler_process = lambda *_a, **_kw: None

    for name, mod in (
        ("sglang", types.ModuleType("sglang")),
        ("sglang.srt", types.ModuleType("sglang.srt")),
        ("sglang.srt.layers", types.ModuleType("sglang.srt.layers")),
        ("sglang.srt.layers.linear", fake_linear_mod),
        ("sglang.srt.managers", types.ModuleType("sglang.srt.managers")),
        ("sglang.srt.managers.io_struct", fake_io_mod),
        ("sglang.srt.managers.scheduler", fake_sched_mod),
        ("sglang.srt.model_loader", types.ModuleType("sglang.srt.model_loader")),
        ("sglang.srt.model_loader.weight_utils", fake_utils_mod),
        ("sglang.srt.models", types.ModuleType("sglang.srt.models")),
        ("sglang.srt.models.qwen3_5", fake_qwen_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    sgl_mod_name = "rlinf.hybrid_engines.sglang.common.sgl_scheduler"
    had_sgl_scheduler = sgl_mod_name in sys.modules
    sgl_scheduler = importlib.import_module(sgl_mod_name)
    try:
        # SGLang <= 0.5.12 style (module.tp_size = 2)
        lin_legacy = _FakeLinear(tp_size=2)
        mod_legacy = _FakeDeltaNet(lin_legacy)
        sgl_scheduler.patch_sglang_presharded_weights(mod_legacy)
        lin_legacy.weight.weight_loader(lin_legacy.weight, torch.ones(8, 2), (0, 1, 2))
        assert lin_legacy.loaded_chunks == [(0, 4), (1, 2), (2, 2)]

        # SGLang >= 0.5.22 style (no tp_size; module.tp_group.world_size = 2)
        lin_new = _FakeLinear(world_size=2)
        mod_new = _FakeDeltaNet(lin_new)
        sgl_scheduler.patch_sglang_presharded_weights(mod_new)
        lin_new.weight.weight_loader(lin_new.weight, torch.ones(8, 2), (0, 1, 2))
        assert lin_new.loaded_chunks == [(0, 4), (1, 2), (2, 2)]

        # SGLang >= 0.5.22 TP=1 style (no tp_size; module.tp_group is None)
        lin_tp1 = _FakeLinear(explicit_none_tp_group=True)
        mod_tp1 = _FakeDeltaNet(lin_tp1)
        sgl_scheduler.patch_sglang_presharded_weights(mod_tp1)
        lin_tp1.weight.weight_loader(lin_tp1.weight, torch.ones(16, 2), (0, 1, 2))
        assert lin_tp1.loaded_chunks == [(0, 8), (1, 4), (2, 4)]
    finally:
        if not had_sgl_scheduler:
            sys.modules.pop(sgl_mod_name, None)
