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

"""Unit tests for Robot-Use LIBERO session environment and shared utilities."""

from __future__ import annotations

import asyncio
import base64
import copy
import io
import os
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

from rlinf.envs import EnvClient, EnvRegistry, EnvServer, ProcessSandbox
from rlinf.envs.robot_use import (
    RobotUseEnv,
    crop_zoom_region,
    draw_coord_ruler,
    encode_rgb_to_png_b64,
    infer_gripper_status,
    matrix_to_rpy,
    rpy_to_matrix,
)
from rlinf.envs.robot_use.libero.controller import (
    MotionController,
    native_grip_direction,
    pd_offsets,
)
from rlinf.envs.robot_use.libero.controller import (
    execute_command as libero_execute_command,
)
from rlinf.envs.robot_use.libero.env import (
    LIBERO_CAMERAS,
    LiberoEpisodeBackend,
    LiberoRobotUseEnv,
    mirror_instruction,
    native_step_budget,
    reset_wait_steps,
)
from rlinf.envs.sim.libero.utils import get_benchmark_overridden
from rlinf.scheduler.connection.http import RPCError


class _WarmProcessTestLiberoEnv(LiberoRobotUseEnv):
    """Top-level picklable subclass verifying ProcessSandbox warm child reuse."""

    def __init__(self, cfg: Any = None, *, seed_offset: int | None = None) -> None:
        super().__init__(cfg=cfg, seed_offset=seed_offset)
        self._releases = 0
        self._episode_num = 0

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        del seed, options
        self._episode_num += 1
        return (
            {
                "instruction": "pick cup",
                "state": {"arm": {"x": 0.0}, "gripper": {"width": 8.0}},
                "image_data": ["img_a", "img_w"],
                "cameras": list(LIBERO_CAMERAS),
                "budget_left_pct": 100,
                "pid": os.getpid(),
                "episode_num": self._episode_num,
                "releases_seen": self._releases,
            },
            {"embodiment": self.EMBODIMENT, "cameras": list(LIBERO_CAMERAS)},
        )

    def step(
        self, action: Any
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        return (
            {
                "state": {"arm": {"x": 1.0}, "gripper": {"width": 8.0}},
                "image_data": None,
                "feedback": {"outcome": "reached"},
                "budget_left_pct": 90,
                "cameras": list(LIBERO_CAMERAS),
            },
            1.0,
            True,
            False,
            {"done": True, "success": True, "outcome": action["tool"]},
        )

    def query(self, request: dict[str, Any]) -> dict[str, Any]:
        return {"payload": {"tool_result": request["tool"], "pid": os.getpid()}}

    def on_release(self) -> None:
        self._releases += 1


def test_robot_use_registry_and_zero_heavy_import_isolation():
    assert issubclass(LiberoRobotUseEnv, RobotUseEnv)

    lib_manifest = EnvRegistry.get("robot_use_libero")
    assert lib_manifest.batched is False
    assert lib_manifest.sandbox == "process"
    assert lib_manifest.verify_import == "libero"
    assert lib_manifest.resources.cpu == 2.0
    assert lib_manifest.resources.memory_mb == 4096

    listed = EnvRegistry.list_envs()
    assert "robot_use_libero" in listed

    # Fresh interpreter check: discovery loads zero torch/ray/numpy/rlinf.agents;
    # resolving lazy classes & sim/libero/utils still loads zero torch/ray/rlinf.agents.
    repo_root = Path(__file__).resolve().parents[2]
    code = (
        "import sys; "
        "from rlinf.envs.registry import EnvRegistry; "
        "assert 'robot_use_libero' in EnvRegistry.list_envs(); "
        "pre_heavy = [m for m in ('torch', 'ray', 'numpy', 'rlinf.agents') if m in sys.modules]; "
        "assert not pre_heavy, f'Unexpected discovery imports: {pre_heavy}'; "
        "import rlinf.envs.robot_use as ru; "
        "import rlinf.envs.sim.libero.utils as lu; "
        "lib_cls = ru.LiberoRobotUseEnv; "
        "post_heavy = [m for m in ('torch', 'ray', 'rlinf.agents') if m in sys.modules]; "
        "assert not post_heavy, f'Unexpected heavy imports: {post_heavy}'; "
        "assert lib_cls.static_spec()['embodiment'] == 'libero'; "
        "assert callable(lu.get_benchmark_overridden)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Isolation check failed:\n{proc.stderr}"


def test_overlay_geometry_and_libero_helpers():
    rgb = np.zeros((64, 96, 3), dtype=np.uint8)
    ruled = draw_coord_ruler(rgb)
    assert ruled.shape == rgb.shape and ruled.dtype == np.uint8
    assert ruled.sum() > 0

    # Tiny images must not raise PIL rectangle ordering errors.
    tiny = np.zeros((8, 12, 3), dtype=np.uint8)
    assert draw_coord_ruler(tiny).shape == tiny.shape

    b64 = encode_rgb_to_png_b64(ruled, compress_level=1)
    raw = base64.b64decode(b64)
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    from PIL import Image

    decoded = Image.open(io.BytesIO(raw))
    assert decoded.size == (96, 64)

    # Shared zoom_crop covers full right/bottom edge (u2=1000, v2=1000 -> x2=w, y2=h).
    edge_img = np.zeros((20, 30, 3), dtype=np.uint8)
    edge_img[-1, -1] = [255, 0, 0]
    seen_crops: list[np.ndarray] = []
    z_full = crop_zoom_region(
        edge_img,
        camera="agentview",
        bbox=[0, 0, 1000, 1000],
        encode_fn=lambda arr: seen_crops.append(arr) or "ok",
        overlay_coord_ruler=False,
    )
    assert z_full["image_data"] == ["ok"]
    assert seen_crops[0][-1, -1, 0] == 255

    assert reset_wait_steps(None) == 10
    assert reset_wait_steps(15) == 15
    assert native_step_budget("libero_spatial") == 220
    assert native_step_budget("libero_10") == 520
    assert native_step_budget("libero_90") == 400
    with pytest.raises(KeyError):
        native_step_budget("unknown_suite")
    assert mirror_instruction("pick the left cup and place on right plate") == (
        "pick the right cup and place on left plate"
    )


def test_libero_aggregated_benchmarks_and_controller_primitives(monkeypatch):
    class FakeBenchmark:
        def __init__(self, task_order_index=0):
            self.task_order_index = task_order_index

    fake_mod = SimpleNamespace(
        Benchmark=FakeBenchmark,
        BENCHMARK_MAPPING={},
        libero_suites=["libero_goal", "libero_spatial", "libero_object", "libero_10"],
        task_maps={
            "libero_goal": {"g0": "goal_0", "g1": "goal_1"},
            "libero_spatial": {"s0": "spatial_0"},
            "libero_object": {"o0": "obj_0"},
            "libero_10": {"l0": "long_0"},
        },
        get_benchmark=lambda name: FakeBenchmark,
    )
    monkeypatch.setattr(
        "rlinf.envs.sim.libero.utils.import_libero_module", lambda _: fake_mod
    )

    gso_cls_1 = get_benchmark_overridden("libero_gso")
    gso_cls_2 = get_benchmark_overridden("libero_gso")
    assert gso_cls_1 is gso_cls_2
    gso = gso_cls_1()
    assert gso.n_tasks == 4
    assert gso.tasks == ["goal_0", "goal_1", "spatial_0", "obj_0"]
    assert gso.task_suite_names == [
        "libero_goal",
        "libero_goal",
        "libero_spatial",
        "libero_object",
    ]

    all_bm = get_benchmark_overridden("libero_all")()
    assert all_bm.n_tasks == 5
    assert all_bm.task_suite_names[-1] == "libero_10"

    # libero_130 also populates per-task task_suite_names.
    bm_130 = get_benchmark_overridden("libero_130")()
    assert bm_130.n_tasks == 5
    assert bm_130.task_suite_names == [
        "libero_goal",
        "libero_goal",
        "libero_spatial",
        "libero_object",
        "libero_10",
    ]

    assert native_grip_direction(1.0, 0.0) == 1.0
    assert native_grip_direction(0.0, 1.0) == -1.0
    assert native_grip_direction(0.5, None) == 0.0
    assert native_grip_direction(0.5, 0.5) == 0.0

    offsets = pd_offsets(
        np.array([0.015, 0.0, -0.03]),
        np.array([0.0, 0.15, 0.0]),
        np.zeros(3),
        np.zeros(3),
    )
    assert np.allclose(offsets, [1.0, 0.0, -1.0, 0.0, 1.0, 0.0], atol=1e-6)

    rpy = np.array([0.25, -0.3, 0.7])
    assert np.allclose(matrix_to_rpy(rpy_to_matrix(rpy)), rpy, atol=1e-6)

    assert infer_gripper_status(8.0, "open") == "open"
    assert infer_gripper_status(3.0, "close") == "holding_object"
    assert infer_gripper_status(0.1, "close") == "closed_empty"
    assert infer_gripper_status(7.8, "close") == "closed_empty"

    none_res = libero_execute_command(None, None, native_budget=10)
    assert none_res["done"] is True and none_res["outcome"] == "parse"


def test_libero_backend_guards_and_env_server_lifecycle(monkeypatch):
    b_default = LiberoEpisodeBackend(
        {"task_suite_name": "libero_spatial", "task_id": 0, "trial_id": 0}, seed=7
    )
    assert b_default._seed == 7
    b_none_seed = LiberoEpisodeBackend(
        {
            "task_suite_name": "libero_spatial",
            "task_id": 0,
            "trial_id": 0,
            "seed": None,
        },
        seed=7,
    )
    assert b_none_seed._seed == 7
    b_override = LiberoEpisodeBackend(
        {"task_suite_name": "libero_spatial", "task_id": 0, "trial_id": 0, "seed": 42},
        seed=7,
    )
    assert b_override._seed == 42

    with pytest.raises(ValueError, match="task_suite_name"):
        LiberoEpisodeBackend({"task_id": 0, "trial_id": 0}).open()

    spec_no_depth = LiberoRobotUseEnv.static_spec({"enable_depth_tools": False})
    assert "pixel_to_3d" not in spec_no_depth["query_tools"]
    assert "zoom_crop" in spec_no_depth["query_tools"]

    # LiberoRobotUseEnv does not mutate process-wide EGL env vars (ProcessSandbox owns device isolation).
    monkeypatch.setenv("MUJOCO_GL", "egl")
    monkeypatch.delenv("MUJOCO_EGL_DEVICE_ID", raising=False)
    monkeypatch.delenv("EGL_DEVICE_ID", raising=False)
    env_inst = LiberoRobotUseEnv(cfg={}, seed_offset=1)
    assert "MUJOCO_EGL_DEVICE_ID" not in os.environ
    assert "EGL_DEVICE_ID" not in os.environ

    with pytest.raises(TypeError, match="does not support fork"):
        copy.deepcopy(env_inst)

    lifecycle_events: list[str] = []

    class FakeLiberoBackend:
        def __init__(self, spec: dict[str, Any], **kwargs: Any) -> None:
            self.spec = dict(spec)
            self.kwargs = dict(kwargs)
            self.closed = False

        def open(self) -> dict[str, Any]:
            lifecycle_events.append(
                f"open:{self.spec.get('task_id')}:seed={self.spec.get('seed')}"
            )
            return {
                "instruction": "pick cup",
                "state": {
                    "arm": {
                        "x": 0.0,
                        "y": 0.0,
                        "z": 10.0,
                        "roll": 0.0,
                        "pitch": 0.0,
                        "yaw": 0.0,
                    },
                    "gripper": {"width": 8.0},
                },
                "image_data": ["img_agent", "img_wrist"],
                "cameras": list(LIBERO_CAMERAS),
                "native_budget": 220,
                "budget_left_pct": 100,
            }

        def query(self, req: dict[str, Any]) -> dict[str, Any]:
            lifecycle_events.append(f"query:{req['tool']}")
            return {
                "payload": {"tool_result": req["tool"], "points": []},
                "image_data": None,
            }

        def step(self, action: dict[str, Any]) -> dict[str, Any]:
            lifecycle_events.append(f"step:{action['tool']}")
            return {
                "state": {
                    "arm": {
                        "x": 1.0,
                        "y": 0.0,
                        "z": 10.0,
                        "roll": 0.0,
                        "pitch": 0.0,
                        "yaw": 0.0,
                    },
                    "gripper": {"width": 8.0},
                },
                "feedback": {
                    "outcome": "reached",
                    "actual_delta_cm": {"dx": 1.0, "dy": 0.0, "dz": 0.0},
                    "gripper_status": "open",
                    "budget_left_pct": 95,
                },
                "image_data": ["img_agent_1", "img_wrist_1"],
                "cameras": list(LIBERO_CAMERAS),
                "done": True,
                "reward": 1.0,
                "success": True,
                "outcome": "reached",
                "native_steps": 10,
                "remaining_native_budget": 210,
                "budget_left_pct": 95,
            }

        def close(self) -> None:
            if not self.closed:
                self.closed = True
                lifecycle_events.append("backend_close")

    monkeypatch.setattr(
        "rlinf.envs.robot_use.libero.env.LiberoEpisodeBackend", FakeLiberoBackend
    )

    async def _run():
        server = EnvServer(
            LiberoRobotUseEnv,
            num_envs=2,
            host="127.0.0.1",
            port=0,
            env_cfg={"camera_height": 128, "enable_depth_tools": True},
        )
        await server.start()
        try:
            client = EnvClient(server.url)
            try:
                health = await client.health()
                assert health["meta"]["spec"]["embodiment"] == "libero"
                assert health["meta"]["spec"]["group_pinned"] is False
                assert "pixel_to_3d" in health["meta"]["spec"]["query_tools"]
                assert "on_release" not in health["methods"]
                assert "static_spec" not in health["methods"]
                assert "query" in health["methods"]

                obs, info = await client.reset(
                    seed=99,
                    options={
                        "task_suite_name": "libero_spatial",
                        "task_id": 3,
                        "seed": None,
                    },
                )
                assert info["embodiment"] == "libero"
                assert obs["cameras"] == list(LIBERO_CAMERAS)
                assert set(obs.keys()) == {
                    "instruction",
                    "state",
                    "image_data",
                    "cameras",
                    "budget_left_pct",
                }

                health_after = await client.health()
                assert health_after["meta"]["spec"]["embodiment"] == "libero"

                q_res = await client.query({"tool": "pixel_to_3d", "points": []})
                assert q_res["payload"]["tool_result"] == "pixel_to_3d"

                with pytest.raises(AttributeError):
                    _ = client.on_release
                with pytest.raises(RPCError):
                    await client._invoke_rpc("on_release", (), {})

                s_obs, reward, terminated, truncated, s_info = await client.step(
                    {"tool": "move_delta", "dx": 1.0}
                )
                assert reward == 1.0 and terminated is True and truncated is False
                assert s_info["success"] is True and "env_end_reason" not in s_info
                assert s_obs["cameras"] == list(LIBERO_CAMERAS)

                await client.release()
                assert "backend_close" in lifecycle_events
            finally:
                await client.close()
        finally:
            await server.close()

    asyncio.run(_run())
    assert lifecycle_events == [
        "open:3:seed=99",
        "query:pixel_to_3d",
        "step:move_delta",
        "backend_close",
    ]


def test_libero_process_sandbox_warm_reuse_and_on_release():
    """LiberoRobotUseEnv hosted via ProcessSandbox reuses one warm child PID
    across episodes and invokes on_release() over IPC between allocations."""

    async def _run():
        server = EnvServer(
            _WarmProcessTestLiberoEnv,
            num_envs=1,
            host="127.0.0.1",
            port=0,
            sandbox=ProcessSandbox(rpc_timeout_s=20.0),
        )
        await server.start()
        c0 = EnvClient(server.url, timeout_s=20.0)
        c1 = EnvClient(server.url, timeout_s=20.0)
        try:
            obs0, _ = await c0.reset()
            child_pid_0 = obs0["pid"]
            assert child_pid_0 != os.getpid()
            assert obs0["episode_num"] == 1
            assert obs0["releases_seen"] == 0
            q0 = await c0.query({"tool": "zoom_crop"})
            assert q0["payload"]["pid"] == child_pid_0
            _, rew, term, trunc, _ = await c0.step({"tool": "move_delta"})
            assert rew == 1.0 and term is True and trunc is False
            await c0.release()

            # Second client reuses the exact same warm child process after on_release().
            obs1, _ = await c1.reset()
            assert obs1["pid"] == child_pid_0
            assert obs1["episode_num"] == 2
            assert obs1["releases_seen"] == 1
            await c1.release()
        finally:
            await c0.close()
            await c1.close()
            await server.close()

    asyncio.run(_run())


def test_enable_zoom_crop_false_and_libero_nonfinite_validation(monkeypatch):
    # LiberoEpisodeBackend enforces enable_zoom_crop=False at runtime.
    backend = LiberoEpisodeBackend(
        {"task_suite_name": "libero_goal", "task_id": 0, "trial_id": 0},
        enable_zoom_crop=False,
    )
    backend._env = object()
    backend._done = False
    backend._rgb_disp = {"agentview": np.zeros((32, 32, 3), dtype=np.uint8)}
    assert backend.query(
        {"tool": "zoom_crop", "camera": "agentview", "bbox": [0, 0, 500, 500]}
    ) == {"error": "zoom_crop_disabled"}

    # LIBERO MotionController rejects NaN / Inf / bool coordinates.
    fake_transform = types.ModuleType("robosuite.utils.transform_utils")
    fake_transform.quat2mat = lambda _q: np.eye(3, dtype=np.float64)
    fake_transform.mat2quat = lambda _m: np.array([0.0, 0.0, 0.0, 1.0])
    fake_utils = types.ModuleType("robosuite.utils")
    fake_utils.transform_utils = fake_transform
    fake_rs = types.ModuleType("robosuite")
    fake_rs.utils = fake_utils
    monkeypatch.setitem(sys.modules, "robosuite", fake_rs)
    monkeypatch.setitem(sys.modules, "robosuite.utils", fake_utils)
    monkeypatch.setitem(sys.modules, "robosuite.utils.transform_utils", fake_transform)

    fake_scene = MagicMock()
    fake_scene.sim.model.body_name2id.return_value = 0
    fake_scene.sim.data.body_xpos = np.zeros((1, 3), dtype=np.float64)
    fake_scene.sim.data.body_xmat = np.eye(3, dtype=np.float64).reshape(1, 9)
    fake_obs = {
        "robot0_eef_pos": np.zeros(3, dtype=np.float64),
        "robot0_eef_quat": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
        "robot0_gripper_qpos": np.array([0.04, -0.04], dtype=np.float64),
    }
    for bad_cmd in (
        {"tool": "move_to", "x": float("nan")},
        {"tool": "move_delta", "dz": float("inf")},
        {"tool": "move_to", "roll": True},
        {"tool": "set_gripper"},
        {"tool": "set_gripper", "state": None},
        {},
        "not_a_mapping",
    ):
        with pytest.raises(ValueError):
            MotionController(fake_scene, fake_obs, bad_cmd)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="mapping"):
        libero_execute_command(object(), ["bad"], native_budget=10)  # type: ignore[arg-type]


def test_libero_atomic_config_repoint_is_concurrent_safe(tmp_path: Path):
    """Concurrent workers against empty or stale LIBERO_CONFIG_PATH never truncate config.yaml."""
    fake_site = tmp_path / "site"
    pkg_dir = fake_site / "libero" / "libero"
    pkg_dir.mkdir(parents=True)
    (fake_site / "libero" / "__init__.py").write_text("", encoding="utf-8")
    (pkg_dir / "__init__.py").write_text(
        "import os, yaml\n"
        "libero_config_path = os.environ.get('LIBERO_CONFIG_PATH', os.path.expanduser('~/.libero'))\n"
        "config_file = os.path.join(libero_config_path, 'config.yaml')\n"
        "def get_default_path_dict(custom_location=None):\n"
        "    root = custom_location or os.path.dirname(os.path.abspath(__file__))\n"
        "    return {\n"
        "        'benchmark_root': root,\n"
        "        'bddl_files': os.path.join(root, 'bddl_files'),\n"
        "        'init_states': os.path.join(root, 'init_files'),\n"
        "        'datasets': os.path.join(root, '../datasets'),\n"
        "        'assets': os.path.join(root, 'assets'),\n"
        "    }\n"
        "def set_libero_default_path(custom_location=None):\n"
        "    os.makedirs(libero_config_path, exist_ok=True)\n"
        "    with open(config_file, 'w') as f:\n"
        "        yaml.dump(get_default_path_dict(custom_location), f)\n"
        "def get_libero_path(query_key):\n"
        "    with open(config_file, 'r') as f:\n"
        "        cfg = dict(yaml.load(f.read(), Loader=yaml.FullLoader))\n"
        "    return cfg[query_key]\n"
        "if not os.path.exists(config_file):\n"
        "    set_libero_default_path()\n",
        encoding="utf-8",
    )

    cfg_dir = tmp_path / "libero_cfg"
    expected_root = os.path.abspath(str(pkg_dir))
    worker_code = (
        "import importlib, os, sys; "
        f"sys.path.insert(0, {str(fake_site)!r}); "
        "from rlinf.envs.sim.libero.utils import ensure_libero_config_before_import, repoint_libero_config; "
        "ensure_libero_config_before_import(); "
        "mod = importlib.import_module('libero.libero'); "
        "repoint_libero_config(mod); "
        "assert os.path.realpath(mod.get_libero_path('benchmark_root')) == "
        f"os.path.realpath({expected_root!r}); "
        "assert mod.get_libero_path('bddl_files').endswith('bddl_files')"
    )

    env = dict(os.environ)
    env["LIBERO_CONFIG_PATH"] = str(cfg_dir)

    # Test both missing config.yaml and stale config.yaml across 12 concurrent processes.
    for setup_stale in (False, True):
        if setup_stale:
            cfg_dir.mkdir(parents=True, exist_ok=True)
            (cfg_dir / "config.yaml").write_text(
                "benchmark_root: /stale/other/venv\n", encoding="utf-8"
            )
        procs = [
            subprocess.Popen(
                [sys.executable, "-c", worker_code],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            for _ in range(12)
        ]
        failures = []
        for p in procs:
            _out, err = p.communicate(timeout=15.0)
            if p.returncode != 0:
                failures.append((p.returncode, err))
        assert not failures, (
            f"Concurrent LIBERO config init failed (stale={setup_stale}): {failures}"
        )


def test_libero_backend_open_rolls_back_on_partial_init_failure(monkeypatch):
    """If LiberoEpisodeBackend.open() fails after creating OffScreenRenderEnv, it closes cleanly."""
    from rlinf.envs.sim.libero import utils as libero_utils

    closed_envs: list[str] = []

    class _FakeOffScreenEnv:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def seed(self, _seed: int) -> None:
            pass

        def reset(self) -> None:
            pass

        def set_init_state(self, _state: Any) -> None:
            pass

        def close(self) -> None:
            closed_envs.append("closed")

    class _FakeSuite:
        task_suite_names = ["libero_spatial"]

        def get_task(self, _task_id: int) -> Any:
            return SimpleNamespace(
                problem_folder="spatial", bddl_file="t0.bddl", language="pick"
            )

        def get_task_init_states(self, _task_id: int) -> list[Any]:
            return [object()]  # only trial_id=0 exists

    fake_base = types.ModuleType("fake_libero_pkg")
    fake_base.get_libero_path = lambda _key: "/tmp"  # type: ignore[attr-defined]
    fake_envs = types.ModuleType("fake_libero_pkg.envs")
    fake_envs.OffScreenRenderEnv = _FakeOffScreenEnv  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fake_libero_pkg", fake_base)
    monkeypatch.setitem(sys.modules, "fake_libero_pkg.envs", fake_envs)
    monkeypatch.setattr(
        libero_utils, "ensure_libero_config_before_import", lambda: None
    )
    monkeypatch.setattr(libero_utils, "repoint_libero_config", lambda _mod: None)
    monkeypatch.setattr(libero_utils, "import_libero_module", lambda _name: fake_envs)
    monkeypatch.setattr(libero_utils, "get_benchmark_overridden", lambda _s: _FakeSuite)

    env = LiberoRobotUseEnv({})
    with pytest.raises(IndexError):
        env.reset(
            options={
                "task_suite_name": "libero_spatial",
                "task_id": 0,
                "trial_id": 99,  # out of range -> fails after OffScreenRenderEnv()
            }
        )
    assert closed_envs == ["closed"]
    assert env._backend is None
    assert env.query({"tool": "pixel_to_3d", "points": []}) == {
        "error": "episode_closed"
    }


def test_libero_reset_gripper_open_false_does_not_report_holding_object(monkeypatch):
    """reset_gripper_open=False sends neutral hold (0.0) and must not set _last_gripper_cmd='close'."""
    from rlinf.envs.sim.libero import utils as libero_utils

    seen_wait_actions: list[np.ndarray] = []

    class _FakeOffScreenEnv:
        def __init__(self, **_kwargs: Any) -> None:
            self.env = SimpleNamespace(
                sim=SimpleNamespace(
                    forward=lambda: None, render=lambda *_a, **_kw: None
                ),
                robots=[],
                _get_observations=lambda force_update=True: {
                    "agentview_image": np.zeros((16, 16, 3), dtype=np.uint8),
                    "robot0_eye_in_hand_image": np.zeros((16, 16, 3), dtype=np.uint8),
                    "robot0_eef_pos": np.zeros(3, dtype=np.float64),
                    "robot0_eef_quat": np.array([0.0, 0.0, 0.0, 1.0]),
                    # ~4.1 cm resting Panda width
                    "robot0_gripper_qpos": np.array([0.0205, -0.0205]),
                },
            )

        def seed(self, _seed: int) -> None:
            pass

        def reset(self) -> None:
            pass

        def set_init_state(self, _state: Any) -> None:
            pass

        def step(self, action: np.ndarray) -> None:
            seen_wait_actions.append(action.copy())

        def close(self) -> None:
            pass

    class _FakeSuite:
        task_suite_names = ["libero_spatial"]

        def get_task(self, _task_id: int) -> Any:
            return SimpleNamespace(
                problem_folder="spatial", bddl_file="t0.bddl", language="pick cup"
            )

        def get_task_init_states(self, _task_id: int) -> list[Any]:
            return [object()]

    fake_base = types.ModuleType("fake_libero_f21")
    fake_base.get_libero_path = lambda _key: "/tmp"  # type: ignore[attr-defined]
    fake_envs = types.ModuleType("fake_libero_f21.envs")
    fake_envs.OffScreenRenderEnv = _FakeOffScreenEnv  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fake_libero_f21", fake_base)
    monkeypatch.setitem(sys.modules, "fake_libero_f21.envs", fake_envs)
    monkeypatch.setattr(
        libero_utils, "ensure_libero_config_before_import", lambda: None
    )
    monkeypatch.setattr(libero_utils, "repoint_libero_config", lambda _mod: None)
    monkeypatch.setattr(libero_utils, "import_libero_module", lambda _name: fake_envs)
    monkeypatch.setattr(libero_utils, "get_benchmark_overridden", lambda _s: _FakeSuite)

    backend = LiberoEpisodeBackend(
        {"task_suite_name": "libero_spatial", "task_id": 0, "trial_id": 0},
        reset_gripper_open=False,
        enable_depth_tools=False,
        num_steps_wait=2,
    )
    monkeypatch.setattr(
        backend,
        "_capture_obs",
        lambda: (
            {
                "arm": {
                    "x": 0.0,
                    "y": 0.0,
                    "z": 10.0,
                    "roll": 0.0,
                    "pitch": 0.0,
                    "yaw": 0.0,
                },
                "gripper": {"width": 4.1},
            },
            ["img_a", "img_w"],
        ),
    )
    try:
        backend.open()
        assert len(seen_wait_actions) == 2
        assert all(a[-1] == 0.0 for a in seen_wait_actions)
        assert backend._last_gripper_cmd == "open"
        assert infer_gripper_status(4.1, backend._last_gripper_cmd) == "open"
    finally:
        backend.close()


def test_libero_seeded_open_determinism_and_lazy_export_route(monkeypatch):
    """open() seeds RNG before OffScreenRenderEnv(..., hard_reset=False); top-level export routes through loader."""
    import rlinf.envs.robot_use as ru
    from rlinf.envs.sim.libero import utils as libero_utils

    assert ru._LAZY_EXPORTS["LiberoRobotUseEnv"] == (
        "rlinf.envs.robot_use.libero",
        "LiberoRobotUseEnv",
    )

    import random

    init_draws: list[tuple[float, float]] = []

    class _SeedProbeOffScreenEnv:
        def __init__(self, **_kwargs: Any) -> None:
            # Simulates _load_model() consuming Python & NumPy RNG during __init__.
            init_draws.append((random.random(), float(np.random.rand())))
            self.env = SimpleNamespace(
                _get_observations=lambda: {},
                sim=SimpleNamespace(
                    forward=lambda: None, render=lambda *_a, **_kw: None
                ),
                robots=[],
            )

        def seed(self, _seed: int) -> None:
            pass

        def reset(self) -> None:
            pass

        def set_init_state(self, _state: Any) -> None:
            pass

        def step(self, _action: np.ndarray) -> None:
            pass

        def close(self) -> None:
            pass

    class _FakeSuite:
        task_suite_names = ["libero_spatial"]

        def get_task(self, _task_id: int) -> Any:
            return SimpleNamespace(
                problem_folder="spatial", bddl_file="t0.bddl", language="pick cup"
            )

        def get_task_init_states(self, _task_id: int) -> list[Any]:
            return [object()]

    fake_base = types.ModuleType("fake_libero_seed")
    fake_base.get_libero_path = lambda _key: "/tmp"  # type: ignore[attr-defined]
    fake_envs = types.ModuleType("fake_libero_seed.envs")
    fake_envs.OffScreenRenderEnv = _SeedProbeOffScreenEnv  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fake_libero_seed", fake_base)
    monkeypatch.setitem(sys.modules, "fake_libero_seed.envs", fake_envs)
    monkeypatch.setattr(
        libero_utils, "ensure_libero_config_before_import", lambda: None
    )
    monkeypatch.setattr(libero_utils, "repoint_libero_config", lambda _mod: None)
    monkeypatch.setattr(libero_utils, "import_libero_module", lambda _name: fake_envs)
    monkeypatch.setattr(libero_utils, "get_benchmark_overridden", lambda _s: _FakeSuite)

    for _ in range(2):
        # Advance global Python & NumPy RNG differently before each episode open.
        _ = [random.random() for _ in range(13)]
        _ = np.random.rand(17)
        backend = LiberoEpisodeBackend(
            {"task_suite_name": "libero_spatial", "task_id": 0, "trial_id": 0},
            seed=1234,
            enable_depth_tools=False,
            num_steps_wait=0,
        )
        monkeypatch.setattr(
            backend,
            "_capture_obs",
            lambda: ({"arm": {"x": 0.0}, "gripper": {"width": 8.0}}, ["a", "b"]),
        )
        try:
            backend.open()
        finally:
            backend.close()

    assert len(init_draws) == 2 and init_draws[0] == init_draws[1]


def test_libero_pixel_to_3d_roundtrip_and_query_validation():
    """Verify 180-deg displayed-frame unprojection math and malformed query guards."""
    h, w = 100, 120
    backend = LiberoEpisodeBackend(
        {"task_suite_name": "libero_spatial", "task_id": 0, "trial_id": 0},
        camera_height=h,
        camera_width=w,
        enable_depth_tools=True,
    )
    backend._env = object()
    backend._done = False
    backend._base_pos = np.array([0.1, -0.2, 0.05], dtype=np.float64)
    backend._base_rot = rpy_to_matrix(np.array([0.0, 0.0, np.pi / 2]))
    backend._last_state = {
        "arm": {
            "x": 10.0,
            "y": -5.0,
            "z": 20.0,
            "roll": 0.0,
            "pitch": 0.0,
            "yaw": 0.0,
        },
        "gripper": {"width": 8.0},
    }

    K = np.array(
        [[100.0, 0.0, w / 2.0], [0.0, 100.0, h / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = rpy_to_matrix(np.array([0.1, -0.2, 0.3]))
    T[:3, 3] = np.array([0.5, 0.1, 0.8], dtype=np.float64)

    # Pick a displayed pixel and ground-truth depth in meters.
    u_disp, v_disp = 300.0, 700.0
    c_disp = int(round(u_disp / 1000.0 * (w - 1)))
    r_disp = int(round(v_disp / 1000.0 * (h - 1)))
    r_cv = r_disp
    c_cv = (w - 1) - c_disp
    r_raw = (h - 1) - r_disp
    c_raw = (w - 1) - c_disp
    z_m = 0.75

    depth_map = np.full((h, w), np.nan, dtype=np.float64)
    depth_map[r_raw, c_raw] = z_m
    backend._depth_m_raw = {"agentview": depth_map}
    backend._cam_K = {"agentview": K}
    backend._cam_T_world_from_cam = {"agentview": T}

    p_cam = np.array(
        [(c_cv - K[0, 2]) * z_m / K[0, 0], (r_cv - K[1, 2]) * z_m / K[1, 1], z_m, 1.0],
        dtype=np.float64,
    )
    p_world = (T @ p_cam)[:3]
    expected_cm = backend._base_rot.T @ (p_world - backend._base_pos) * 100.0

    res = backend.query(
        {
            "tool": "pixel_to_3d",
            "points": [
                {"camera": "agentview", "u": u_disp, "v": v_disp, "label": "cup"}
            ],
        }
    )
    pts = res["payload"]["points"]
    assert len(pts) == 1
    pt = pts[0]
    assert pt["label"] == "cup"
    assert pt["depth_cm"] == 75.0
    assert abs(pt["pos_cm"]["x"] - expected_cm[0]) <= 0.1
    assert abs(pt["pos_cm"]["y"] - expected_cm[1]) <= 0.1
    assert abs(pt["pos_cm"]["z"] - expected_cm[2]) <= 0.1
    assert abs(pt["delta_from_eef_cm"]["dx"] - (expected_cm[0] - 10.0)) <= 0.1

    # Malformed query inputs return structured error dicts instead of raising.
    assert "error" in backend.query(None)  # type: ignore[arg-type]
    assert "error" in backend.query({"tool": "pixel_to_3d", "points": 123})
    assert "error" in backend.query(
        {"tool": "pixel_to_3d", "points": [{"camera": "agentview", "u": 1500, "v": 0}]}
    )
    assert "error" in backend.query(
        {"tool": "pixel_to_3d", "points": [{"camera": "agentview", "u": 0, "v": 0}]}
    )
    assert "error" in backend.query({"tool": "unknown_tool"})


def test_libero_controller_closed_loop_and_backend_step(monkeypatch):
    """Exercise MotionController.move(), ActionProgress, execute_command(), and LiberoEpisodeBackend.step()."""
    from scipy.spatial.transform import Rotation

    fake_transform = types.ModuleType("robosuite.utils.transform_utils")
    fake_transform.quat2mat = lambda q: Rotation.from_quat(q).as_matrix()
    fake_transform.mat2quat = lambda m: Rotation.from_matrix(m).as_quat()
    fake_transform.quat_inverse = lambda q: np.array([-q[0], -q[1], -q[2], q[3]])
    fake_transform.quat_multiply = lambda q1, q2: (
        Rotation.from_quat(q1) * Rotation.from_quat(q2)
    ).as_quat()
    fake_transform.quat2axisangle = lambda q: Rotation.from_quat(q).as_rotvec()
    fake_control = types.ModuleType("robosuite.utils.control_utils")
    fake_control.opspace_matrices = lambda *a: (
        np.eye(6),
        np.eye(3),
        np.eye(3),
        np.eye(6),
    )
    fake_utils = types.ModuleType("robosuite.utils")
    fake_utils.transform_utils = fake_transform
    fake_utils.control_utils = fake_control
    fake_rs = types.ModuleType("robosuite")
    fake_rs.utils = fake_utils
    monkeypatch.setitem(sys.modules, "robosuite", fake_rs)
    monkeypatch.setitem(sys.modules, "robosuite.utils", fake_utils)
    monkeypatch.setitem(sys.modules, "robosuite.utils.transform_utils", fake_transform)
    monkeypatch.setitem(sys.modules, "robosuite.utils.control_utils", fake_control)

    class _KinematicScene:
        def __init__(
            self,
            *,
            base_yaw: float = 0.0,
            blocked: bool = False,
            succeed_on_step: int | None = None,
            min_gap: float = 0.0,
        ) -> None:
            self.pos = np.array([0.2, 0.0, 0.3], dtype=np.float64)
            self.quat = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
            self.gap = 0.08
            self.blocked = blocked
            self.succeed_on_step = succeed_on_step
            self.min_gap = min_gap
            self.steps = 0
            self.vel = np.zeros(3, dtype=np.float64)
            self.ang_vel = np.zeros(3, dtype=np.float64)
            base_rot = rpy_to_matrix(np.array([0.0, 0.0, base_yaw]))
            self.gripper = SimpleNamespace(current_action=np.array([1.0]))
            self.robots = [
                SimpleNamespace(
                    gripper=self.gripper,
                    controller=SimpleNamespace(eef_name="eef", uncoupling=False),
                    _ref_joint_pos_indexes=np.arange(7),
                    _ref_joint_indexes=np.arange(7),
                )
            ]
            self.sim = SimpleNamespace(
                model=SimpleNamespace(
                    body_name2id=lambda _name: 0,
                    jnt_range=np.column_stack([np.full(7, -3.0), np.full(7, 3.0)]),
                ),
                data=SimpleNamespace(
                    body_xpos=np.zeros((1, 3), dtype=np.float64),
                    body_xmat=base_rot.reshape(1, 9),
                    qpos=np.zeros(7, dtype=np.float64),
                    get_site_xvelp=lambda _s: self.vel,
                    get_site_xvelr=lambda _s: self.ang_vel,
                ),
                forward=lambda: None,
                render=lambda *_a, **_kw: None,
            )

        def _get_observations(self, force_update: bool = True) -> dict[str, Any]:
            del force_update
            return {
                "robot0_eef_pos": self.pos.copy(),
                "robot0_eef_quat": self.quat.copy(),
                "robot0_gripper_qpos": np.array([self.gap / 2.0, -self.gap / 2.0]),
            }

        def step(self, action: np.ndarray):
            self.steps += 1
            if not self.blocked:
                self.pos = self.pos + action[:3] * 0.05
                rot_delta = action[3:6] * 0.5
                if np.linalg.norm(rot_delta) > 1e-8:
                    self.quat = (
                        Rotation.from_rotvec(rot_delta) * Rotation.from_quat(self.quat)
                    ).as_quat()
            grip_cmd = float(action[6])
            if grip_cmd != 0.0:
                self.gripper.current_action = np.array(
                    [
                        np.clip(
                            self.gripper.current_action[0] - grip_cmd * 0.25, -1.0, 1.0
                        )
                    ]
                )
                self.gap = max(
                    self.min_gap,
                    min(0.08, self.gap - grip_cmd * 0.015),
                )
            done = (
                self.succeed_on_step is not None and self.steps >= self.succeed_on_step
            )
            return self._get_observations(), (1.0 if done else 0.0), done, {}

    # 1. move_delta in rotated base frame (+pi/2 yaw -> base +x maps to world +y).
    scene = _KinematicScene(base_yaw=np.pi / 2)
    res_move = libero_execute_command(
        scene, {"tool": "move_delta", "dx": 5.0}, native_budget=50
    )
    assert res_move["outcome"] == "reached" and res_move["done"] is False
    assert abs(res_move["feedback"]["actual_delta_cm"]["dx"] - 5.0) <= 0.3
    assert scene.pos[1] > 0.04

    # 2. Whitespace-padded set_gripper closes onto an object (gap stops at 3 cm -> holding_object).
    scene_grip = _KinematicScene(min_gap=0.03)
    res_grip = libero_execute_command(
        scene_grip,
        {"tool": " set_gripper ", "state": "close"},
        native_budget=50,
        last_gripper_cmd="open",
    )
    assert res_grip["outcome"] == "reached"
    assert res_grip["last_gripper_cmd"] == "close"
    assert res_grip["feedback"]["gripper_status"] == "holding_object"

    # 3. Blocked arm stops cleanly via ActionProgress stall detector.
    scene_blocked = _KinematicScene(blocked=True)
    res_blocked = libero_execute_command(
        scene_blocked, {"tool": "move_delta", "dx": 10.0}, native_budget=50
    )
    assert res_blocked["outcome"] == "stopped" and res_blocked["done"] is False
    assert res_blocked["native_steps"] < 10

    # 4. Early task_done success and budget exhaustion.
    scene_succ = _KinematicScene(succeed_on_step=2)
    res_succ = libero_execute_command(
        scene_succ, {"tool": "move_delta", "dx": 10.0}, native_budget=50
    )
    assert res_succ["done"] is True and res_succ["success"] is True
    assert res_succ["reward"] == 1.0 and res_succ["outcome"] == "done"

    res_zero = libero_execute_command(
        _KinematicScene(), {"tool": "move_delta", "dx": 1.0}, native_budget=0
    )
    assert res_zero["done"] is True and res_zero["outcome"] == "budget"

    # 5. LiberoEpisodeBackend.step() decrements budget, drops images on done, and guards already_done.
    backend = LiberoEpisodeBackend(
        {"task_suite_name": "libero_spatial", "task_id": 0, "trial_id": 0},
        enable_depth_tools=False,
    )
    backend._env = _KinematicScene(succeed_on_step=2)
    backend._initial_native_budget = 20
    backend._remaining_native_budget = 20
    backend._done = False
    monkeypatch.setattr(
        backend,
        "_capture_obs",
        lambda: ({"arm": {"x": 0.0}, "gripper": {"width": 8.0}}, ["img0", "img1"]),
    )

    step1 = backend.step({"tool": "move_delta", "dx": 10.0})
    assert step1["done"] is True and step1["success"] is True
    assert step1["image_data"] is None
    assert step1["remaining_native_budget"] == 18
    assert step1["budget_left_pct"] == 90

    step2 = backend.step({"tool": "move_delta", "dx": 1.0})
    assert step2["done"] is True and step2["outcome"] == "already_done"
    assert step2["native_steps"] == 0
