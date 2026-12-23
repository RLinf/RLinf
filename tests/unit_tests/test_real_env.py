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

"""Tests for real-world tasks, teleoperation, configuration, and layout."""

from __future__ import annotations

import dataclasses
import errno
import importlib
import importlib.util
import io
import os
import pickle
import re
import signal
import subprocess
import sys
import textwrap
import threading
import time
import types
import warnings
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional
from unittest.mock import Mock

import gymnasium as gym
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

import rlinf.scheduler.hardware.accelerators.amd_gpu as amd_gpu
import rlinf.scheduler.hardware.accelerators.nvidia_gpu as nvidia_gpu
import rlinf.utils.robosuite_compat as robosuite_compat
from rlinf.envs.real import load_tasks
from rlinf.envs.real.dosw1.base import DOSW1Env, DOSW1EnvConfig
from rlinf.envs.real.franka.base import FrankaEnv
from rlinf.envs.real.franka.dual_franka_joint import (
    DualFrankaJointEnv,
)
from rlinf.envs.real.gim_arm.base import GimArmEnv, GimArmEnvConfig
from rlinf.envs.real.wrappers.teleop.config import (  # noqa: E402
    NO_DEVICE,
    resolve_teleop_device,
    resolve_teleop_devices,
)
from rlinf.envs.real.wrappers.teleop.intervention import (  # noqa: E402
    TeleopDevice,
    TeleopIntervention,
    TeleopSample,
)
from rlinf.envs.real.xsquare.base import Turtle2Env, Turtle2EnvConfig
from rlinf.envs.sim.robotwin import robotwin_env
from rlinf.envs.utils import partition_success_seeds
from rlinf.robotics import (
    DualFrankaConfig,
    FrankaConfig,
    PiperConfig,
    SO101Config,
    TianjiConfig,
)
from rlinf.robotics.discovery import RobotDiscovery
from rlinf.scheduler.hardware import AcceleratorType, AcceleratorUtil
from rlinf.scheduler.hardware.accelerators.amd_gpu import DRI_PRIME_ENV, AMDGPUManager
from rlinf.scheduler.hardware.accelerators.nvidia_gpu import (
    EGL_DEVICE_ID_ENV_VARS,
    NvidiaGPUManager,
)
from rlinf.scheduler.manager.net_emulation import (
    CrossDCPair,
    NetEmulationConfig,
    NetEmulationManager,
)

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _robot_info(config):
    """Describe test hardware without probing a physical device."""
    if config is None:
        return None
    from rlinf.robotics.discovery import RobotDiscovery, RobotInfo

    robot_type = next(
        name
        for name, registration in RobotDiscovery.registry.items()
        if isinstance(config, registration.config_cls)
    )
    return RobotInfo(
        type=robot_type, model=config.hardware_model(robot_type), config=config
    )


def _assert_legacy_transition(env) -> None:
    observation, _ = env.reset()
    transition = env.step(env.action_space.sample())

    assert set(observation) == {"state", "frames"}
    assert set(transition[0]) == {"state", "frames"}
    assert len(transition) == 5
    env.close()


@pytest.mark.parametrize(
    ("module_name", "class_name", "override"),
    [
        (
            "rlinf.envs.real.franka",
            "FrankaEnv",
            {"step_frequency": 10000.0},
        ),
        ("rlinf.envs.real.lekiwi", "LeKiwiDriveEnv", {}),
        ("rlinf.envs.real.so101", "SO101ReachEnv", {}),
        ("rlinf.envs.real.r2", "R2ReachEnv", {}),
        ("rlinf.envs.real.ur5e", "URCollectionEnv", {}),
        ("rlinf.envs.real.tianji", "TianjiReachEnv", {}),
    ],
)
def test_a_hardware_free_env_repeats_with_a_seed(module_name, class_name, override):
    """reset(seed=...) must pin what a dummy env reports.

    With no hardware the env samples its declared space, and a Gymnasium
    space seeds itself from entropy. Two runs of one config then disagree on
    every value, so a dummy end-to-end run can only catch a change of shape.
    That is how an observation built from two different moments went
    unnoticed: it was correctly shaped every time.
    """
    import importlib

    from robot_mocks import mocked_sdks

    def observe(seed):
        with mocked_sdks():
            env_cls = getattr(importlib.import_module(module_name), class_name)
            cfg = {"is_dummy": True, "enable_camera_player": False, **override}
            try:
                env = env_cls(
                    override_cfg=cfg,
                    worker_info=None,
                    env_idx=0,
                    robot_info=_robot_info(
                        FrankaConfig(node_rank=0, camera_serials=["dummy"])
                        if class_name == "FrankaEnv"
                        else None
                    ),
                )
            except TypeError:
                env = env_cls(cfg)
            observation, _ = env.reset(seed=seed)
            return np.concatenate(
                [
                    np.asarray(v).reshape(-1)
                    for _, v in sorted(observation["state"].items())
                ]
            )

    assert np.array_equal(observe(7), observe(7)), "the same seed must repeat"
    assert not np.array_equal(observe(7), observe(8)), "a different seed must differ"


def test_lekiwi_step_drives_for_one_period_then_stops():
    """A step commands velocity for one period, then stops the wheels.

    The stop-after-step contract is the dead-man's grip: a base whose
    controller stops stepping must stop moving.
    """
    from robot_mocks import mocked_sdks

    from rlinf.envs.real.lekiwi import LeKiwiDriveEnv
    from rlinf.robotics import LeKiwiConfig

    with mocked_sdks() as made:
        env = LeKiwiDriveEnv(
            {
                "is_dummy": False,
                "enable_camera_player": False,
                "step_frequency": 1000.0,
                "camera_names": {"0": "front"},
                "frame_size": [64, 48],
            },
            worker_info=None,
            env_idx=0,
            robot_info=_robot_info(
                LeKiwiConfig(
                    node_rank=None,
                    serial_port="/dev/ttyACM0",
                    camera_serials=["0"],
                    camera_type="uvc",
                )
            ),
        )
        try:
            observation, _ = env.reset()
            # A named camera reports under its configured frame name.
            assert set(observation["frames"]) == {"front"}
            assert observation["frames"]["front"].shape == (48, 64, 3)
            np.testing.assert_allclose(
                observation["state"]["velocity"], np.zeros(3), atol=1e-6
            )

            observation, reward, terminated, truncated, _ = env.step(
                np.array([0.1, 0.0, 0.0])
            )
            # The reward is nominal: a task, not the env, decides success.
            assert reward == 0.0
            assert not terminated and not truncated
            np.testing.assert_allclose(
                observation["state"]["velocity"], [0.1, 0.0, 0.0], atol=0.02
            )

            bus = made["lerobot.motors.feetech"].FeetechMotorsBus.instances[-1]
            # The step's wheel commands, then the dead-man stop.
            assert any(bus.commands[-2].values())
            assert not any(bus.commands[-1].values())

            # A command beyond the limits is clipped, never passed through.
            observation, *_ = env.step(np.array([9.0, 9.0, 900.0]))
            limits = np.array([0.5, 0.5, 90.0])
            assert np.all(np.abs(observation["state"]["velocity"]) <= limits + 1e-6)
        finally:
            env.close()
        assert not bus.is_connected


@pytest.mark.parametrize("frame_size", [(32, 32), (64, 32), (32, 64)])
def test_lekiwi_camera_keeps_object_proportions(monkeypatch, frame_size):
    from robot_mocks import mocked_sdks

    from rlinf.envs.real.lekiwi import LeKiwiDriveEnv
    from rlinf.robotics import LeKiwiConfig

    # A square centered in a 4:3 capture must stay square in every observation.
    delivered = np.zeros((480, 640, 3), dtype=np.uint8)
    delivered[180:300, 260:380] = 255
    with mocked_sdks() as made:
        capture = made["cv2"].VideoCapture
        read = capture.read
        requested_shapes = []

        def read_pattern(device):
            ok, requested = read(device)
            requested_shapes.append(requested.shape)
            return ok, delivered.copy()

        monkeypatch.setattr(capture, "read", read_pattern)
        env = LeKiwiDriveEnv(
            {
                "enable_camera_player": False,
                "frame_size": frame_size,
                "camera_names": {"0": "front"},
            },
            robot_info=_robot_info(
                LeKiwiConfig(
                    node_rank=None,
                    serial_port="/dev/ttyACM0",
                    camera_serials=["0"],
                    camera_type="uvc",
                )
            ),
        )
        try:
            observation, _ = env.reset()
            assert requested_shapes and set(requested_shapes) == {(480, 640, 3)}
            frame = observation["frames"]["front"]
            assert frame.shape == (*frame_size[::-1], 3)
            y, x = np.where(frame[:, :, 0] > 200)
            assert x.size > 0
            assert x.max() - x.min() == y.max() - y.min()
        finally:
            env.close()


def test_lekiwi_registers_the_versioned_task():
    from rlinf.envs.real import lekiwi

    spec = gym.spec("LeKiwiDriveEnv-v1")
    assert spec.version == 1
    assert spec.entry_point == f"{lekiwi.__name__}:create_LeKiwiDriveEnv"


def test_lekiwi_accepts_a_zero_camera_max_age():
    """Zero is the synchronous mode: every step waits for a fresh frame."""
    from robot_mocks import mocked_sdks

    from rlinf.envs.real.lekiwi import LeKiwiDriveEnv
    from rlinf.robotics import LeKiwiConfig

    robot_info = _robot_info(
        LeKiwiConfig(
            node_rank=None,
            serial_port="/dev/ttyACM0",
            camera_serials=["0"],
            camera_type="uvc",
        )
    )
    cfg = {
        "is_dummy": False,
        "enable_camera_player": False,
        "camera_names": {"0": "front"},
    }
    with mocked_sdks():
        env = LeKiwiDriveEnv(
            {**cfg, "camera_max_age": 0.0},
            worker_info=None,
            env_idx=0,
            robot_info=robot_info,
        )
        try:
            assert env.config.camera_max_age == 0.0
        finally:
            env.close()

        with pytest.raises(
            ValueError, match="camera_max_age must be finite and nonnegative"
        ):
            LeKiwiDriveEnv(
                {**cfg, "camera_max_age": -0.1},
                worker_info=None,
                env_idx=0,
                robot_info=robot_info,
            )


def test_lekiwi_rejects_duplicate_frame_names():
    """Two cameras mapped to one frame name would overwrite each other."""
    from robot_mocks import mocked_sdks

    from rlinf.envs.real.lekiwi import LeKiwiDriveEnv
    from rlinf.robotics import LeKiwiConfig

    with mocked_sdks():
        # The names are resolved while the robot is composed, before any
        # connection opens.
        with pytest.raises(ValueError, match="frame names must be unique"):
            LeKiwiDriveEnv(
                {
                    "is_dummy": False,
                    "enable_camera_player": False,
                    "camera_names": {"0": "front", "1": "front"},
                },
                worker_info=None,
                env_idx=0,
                robot_info=_robot_info(
                    LeKiwiConfig(
                        node_rank=None,
                        serial_port="/dev/ttyACM0",
                        camera_serials=["0", "1"],
                        camera_type="uvc",
                    )
                ),
            )


def test_a_franka_observation_comes_from_one_snapshot():
    """Every field a policy sees must describe the same instant.

    _read_robot takes one snapshot per step and the observation is built from
    it. Reading the gripper live instead would mix two moments in one
    recorded transition, by up to a control period.
    """
    import ast
    import inspect
    import textwrap

    source = textwrap.dedent(inspect.getsource(FrankaEnv._get_observation))
    tree = ast.parse(source)

    reads = {
        ast.unparse(node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute)
        and ast.unparse(node).startswith(("self._franka_state", "self._end_effector"))
    }
    live = sorted(r for r in reads if r.startswith("self._end_effector"))

    assert live == [], (
        f"the observation reads hardware directly: {live}. "
        "Take the value from self._franka_state, which _read_robot fills once."
    )


@pytest.mark.placement
@pytest.mark.parametrize("camera_type", ["realsense", "orbbec"])
def test_franka_depth_reaches_the_observation_only_when_asked_for(camera_type):
    """A rig without a depth camera keeps the schema a policy already reads.

    Depth arrives as its own key rather than a fourth channel, so an existing
    policy sees the frames it always saw and one that wants depth reads
    metres without knowing which camera produced them.
    """
    from robot_mocks import mocked_sdks
    from robot_mocks.cameras import DEPTH_FAR, DEPTH_NEAR, DEPTH_SCALE, SERIAL

    from rlinf.scheduler import AcceleratorType, AcceleratorUtil

    # get_accelerator_type returns the type as a plain string, so compare by
    # value; `is` against the enum member is never true.
    if AcceleratorUtil.get_accelerator_type() == AcceleratorType.MUSA_GPU:
        # This test builds a second rig after closing the first, and MUSA
        # reserves so much address space per process that the second placement
        # cannot allocate its worker. The unit-test workflow already runs
        # placement tests one per process for the same reason.
        pytest.skip("MUSA cannot place a second rig in one process")

    with mocked_sdks():
        from rlinf.envs.real.franka.base import FrankaEnv

        def build(enable_camera_depth):
            return FrankaEnv(
                override_cfg={
                    "enable_camera_depth": enable_camera_depth,
                    "enable_camera_player": False,
                },
                worker_info=None,
                env_idx=0,
                robot_info=_robot_info(
                    FrankaConfig(
                        node_rank=0,
                        robot_ip="0.0.0.0",
                        camera_serials=[SERIAL],
                        camera_type=camera_type,
                        disable_validate=True,
                    )
                ),
            )

        env = build(False)
        try:
            observation, _ = env.reset()
            assert set(env.observation_space.spaces) == {"state", "frames"}
            assert set(observation) == {"state", "frames"}
        finally:
            env.close()

        env = build(True)
        try:
            observation, _ = env.reset()
            assert set(observation) == {"state", "frames", "depths"}
            depth = observation["depths"]["wrist_1"]
            frame = observation["frames"]["wrist_1"]
            # Cropped and resized to the same view as the frame beside it.
            assert depth.shape == frame.shape[:2]
            assert depth.dtype == np.float32
            # Resampling by nearest keeps every pixel at a distance something
            # was actually measured at; averaging would invent readings between
            # the near and far halves, where nothing is.
            distances = np.unique(depth)
            assert len(distances) == 2
            assert np.allclose(
                distances, [DEPTH_NEAR * DEPTH_SCALE, DEPTH_FAR * DEPTH_SCALE]
            )
        finally:
            env.close()


def test_depth_reaches_the_policy_split_like_the_frames_beside_it():
    """A policy reads depth the way it reads images: main view, then the rest.

    The runner never sees the per-camera dict, so depth has to follow the same
    main/extra split as the frames, keyed by the same camera.
    """
    from rlinf.envs.real.env import RealWorldEnv

    def wrap(raw_observation):
        env = RealWorldEnv.__new__(RealWorldEnv)
        env.main_image_key = "wrist_1"
        env.task_descriptions = ["pick up the cube"]
        return env._wrap_obs(raw_observation)

    frames = {
        "wrist_1": np.zeros((1, 4, 4, 3), dtype=np.uint8),
        "wrist_2": np.ones((1, 4, 4, 3), dtype=np.uint8),
    }
    state = {"tcp_pose": np.zeros((1, 7), dtype=np.float32)}

    observation = wrap({"state": state, "frames": frames})
    assert "main_depths" not in observation
    assert "extra_view_depths" not in observation

    observation = wrap(
        {
            "state": state,
            "frames": frames,
            "depths": {
                "wrist_1": np.full((1, 4, 4), 0.5, dtype=np.float32),
                "wrist_2": np.full((1, 4, 4), 1.5, dtype=np.float32),
            },
        }
    )
    assert observation["main_depths"].shape == (1, 4, 4)
    assert torch.allclose(observation["main_depths"], torch.tensor(0.5))
    # The extra views stack on axis 1, as the extra images do.
    assert observation["extra_view_depths"].shape == (1, 1, 4, 4)
    assert torch.allclose(observation["extra_view_depths"], torch.tensor(1.5))


def test_franka_dummy_preserves_legacy_policy_schema():
    env = FrankaEnv(
        override_cfg={
            "is_dummy": True,
            "enable_camera_player": False,
            "step_frequency": 10000.0,
        },
        worker_info=None,
        env_idx=0,
        robot_info=_robot_info(FrankaConfig(node_rank=0, camera_serials=["dummy"])),
    )

    assert env.action_space.shape == (7,)
    assert env.robot is None
    _assert_legacy_transition(env)


def test_dual_franka_dummy_preserves_legacy_policy_schema():
    env = DualFrankaJointEnv(
        override_cfg={
            "is_dummy": True,
            "enable_camera_player": False,
            "step_frequency": 10000.0,
        },
        worker_info=None,
        env_idx=0,
        robot_info=_robot_info(
            DualFrankaConfig(node_rank=0, base_camera_serials=["dummy"])
        ),
    )

    assert env.action_space.shape == (16,)
    assert env.robot is None
    _assert_legacy_transition(env)


def test_gim_arm_dummy_preserves_legacy_policy_schema():
    env = GimArmEnv(
        config=GimArmEnvConfig(
            is_dummy=True,
            enable_camera_player=False,
            step_frequency=10000.0,
        ),
        worker_info=None,
        robot_info=None,
        env_idx=0,
    )

    assert env.action_space.shape == (7,)
    assert env.robot is None
    _assert_legacy_transition(env)


def test_dosw1_dummy_preserves_legacy_policy_schema():
    env = DOSW1Env(
        config=DOSW1EnvConfig(
            is_dummy=True,
            camera_names=[],
            enable_camera_player=False,
            step_frequency=10000.0,
        ),
        worker_info=None,
        robot_info=None,
        env_idx=0,
    )

    assert env.action_space.shape == (14,)
    assert env.robot is None
    _assert_legacy_transition(env)


def test_dosw1_pick_reports_an_automatic_pick_as_success(monkeypatch):
    """A pick that reaches the lift target counts without the operator's key."""
    from rlinf.envs.real.dosw1.pick import PickEnv

    env = PickEnv(
        {
            "is_dummy": True,
            "camera_names": [],
            "enable_camera_player": False,
            "step_frequency": 10000.0,
        }
    )
    env.reset()

    def reach_the_lift_target(obs, gripper_changed=False):
        env.task_success = True
        return 1.0

    monkeypatch.setattr(env, "_calc_step_reward", reach_the_lift_target)
    _, reward, _, _, info = env.step(np.zeros(14, dtype=np.float32))
    assert reward == 1.0
    assert info["success"] is True


def test_turtle2_dummy_preserves_legacy_policy_schema():
    env = Turtle2Env(
        config=Turtle2EnvConfig(
            is_dummy=True,
            step_frequency=10000.0,
        ),
        worker_info=None,
        robot_info=None,
        env_idx=0,
    )

    assert env.action_space.shape == (7,)
    assert env.robot is None
    _assert_legacy_transition(env)


class _TerminatingEnv(gym.Env):
    """Terminates on its second step and counts how often it is reset."""

    observation_space = gym.spaces.Box(-1, 1, shape=(1,), dtype=np.float32)
    action_space = gym.spaces.Box(-1, 1, shape=(1,), dtype=np.float32)

    def __init__(self):
        self.step_count = 0
        self.resets = 0

    def reset(self, *, seed=None, options=None):
        self.resets += 1
        self.step_count = 0
        return np.array([0.0], dtype=np.float32), {}

    def step(self, action):
        self.step_count += 1
        return (
            np.array([self.step_count], dtype=np.float32),
            float(self.step_count),
            self.step_count >= 2,
            False,
            {},
        )


def test_the_vector_env_keeps_stepping_a_terminated_env():
    """The runner resets on its own schedule, so the batch must not.

    gymnasium renamed the batch arrays in 1.x and added an autoreset mode
    whose DISABLED setting refuses to step a terminated env rather than
    carrying on, so both halves are worth pinning: nothing is reset, and the
    observation is the one the env produced after it terminated.
    """
    from rlinf.envs.real.venv import NoAutoResetSyncVectorEnv

    env = NoAutoResetSyncVectorEnv([_TerminatingEnv, _TerminatingEnv])
    try:
        env.reset(seed=0)
        after_reset = [inner.resets for inner in env.envs]
        for _ in range(4):
            observation, reward, terminated, truncated, _ = env.step(
                np.zeros((2, 1), dtype=np.float32)
            )

        assert [inner.resets for inner in env.envs] == after_reset
        assert terminated.tolist() == [True, True]
        assert observation.ravel().tolist() == [4.0, 4.0]
        assert reward.tolist() == [4.0, 4.0]
    finally:
        env.close()


def _turtle2_camera_check(camera_ids, ready):
    """Run _check_cameras against a rig with the given cameras."""
    env = Turtle2Env.__new__(Turtle2Env)
    env.config = SimpleNamespace(is_dummy=False)
    env.hardware = SimpleNamespace(camera_ids=list(camera_ids))
    env._camera_parts = lambda: [
        SimpleNamespace(is_ready=lambda state=state: state) for state in ready
    ]
    env._check_cameras()


def test_turtle2_accepts_a_camera_selected_by_a_nonzero_id():
    """``camera_ids`` selects hardware; the parts are named by position.

    The shipped default is ``[2]``, one camera, so reading the id as a slot
    rejected a healthy rig.
    """
    _turtle2_camera_check([2], [True])
    _turtle2_camera_check([1], [True])
    _turtle2_camera_check([0, 1, 2], [True, True, True])


def test_turtle2_refuses_a_camera_that_is_not_delivering():
    """A stalled camera is still named by the id that selected it."""
    with pytest.raises(ValueError, match="Camera 3 not available"):
        _turtle2_camera_check([2], [False])
    # Built short: the robot has fewer cameras than the config asked for.
    with pytest.raises(ValueError, match="Camera 3 not available"):
        _turtle2_camera_check([2], [])
    with pytest.raises(ValueError, match="Camera 2 not available"):
        _turtle2_camera_check([0, 1, 2], [True, False, True])


def test_franka_builds_cameras_after_applying_hardware_info(monkeypatch):
    from rlinf.envs.real.franka.base import FrankaEnvConfig
    from rlinf.robotics import FrankaConfig, RobotInfo
    from rlinf.robotics.robots.franka import FrankaRobot

    captured = {}

    class BuiltRobot:
        def connect(self):
            pass

        def child(self, name, part_type=None):
            # The env reaches for the arm and, beside it, the end effector,
            # naming the class it expects each to be.
            assert name in ("arm", "end_effector")
            assert part_type is not None, "the env should say what it expects"
            # is_hand is part of the end-effector contract: the env asks the
            # part which kind it is rather than trusting the config alone.
            return SimpleNamespace(owner=object(), is_hand=False, is_gripper=True)

    def build(**kwargs):
        captured.update(kwargs)
        return BuiltRobot()

    monkeypatch.setattr(FrankaRobot, "build", build)
    env = FrankaEnv.__new__(FrankaEnv)
    env.config = FrankaEnvConfig()
    env.robot_info = RobotInfo(
        type="Robot",
        model="Franka",
        config=FrankaConfig(
            node_rank=0,
            robot_ip="10.0.0.1",
            camera_serials=["hardware-camera"],
        ),
    )
    env.env_idx = 0
    env.node_rank = 0
    env.env_worker_rank = 3
    env.hardware = env.robot_info.config

    env._setup_hardware()

    assert [info.serial_number for info in env._camera_infos] == ["hardware-camera"]
    assert list(captured["cameras"]) == ["wrist_1"]


def test_gim_arm_reopens_the_existing_camera_after_a_stall(monkeypatch):
    from rlinf.robotics.parts.cameras import CameraInfo

    class Camera:
        def __init__(self):
            self._camera_info = CameraInfo("wrist_1", "camera")
            self.reads = 0
            self.reopens = 0

        @property
        def name(self) -> str:
            """As BaseCamera exposes it, so the env need not reach inside."""
            return self._camera_info.name

        def get_frame(self):
            self.reads += 1
            if self.reads == 1:
                raise __import__("queue").Empty
            return np.zeros((8, 8, 3), dtype=np.uint8)

        def reopen(self):
            self.reopens += 1

    env = GimArmEnv.__new__(GimArmEnv)
    camera = Camera()
    env._cameras = [camera]
    env._logger = SimpleNamespace(warning=lambda *args, **kwargs: None)
    env.camera_player = SimpleNamespace(put_frame=lambda frames: None)
    env.observation_space = gym.spaces.Dict(
        {
            "frames": gym.spaces.Dict(
                {"wrist_1": gym.spaces.Box(0, 255, shape=(4, 4, 3), dtype=np.uint8)}
            )
        }
    )
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)

    frames = env._get_camera_frames()

    assert camera.reopens == 1
    assert frames["wrist_1"].shape == (4, 4, 3)


@pytest.mark.parametrize("attempts", [0, 1.5, True])
def test_so101_camera_retry_budget_requires_positive_integer(attempts):
    from rlinf.envs.real.so101 import SO101ReachEnv

    with pytest.raises(ValueError, match="camera_reopen_attempts"):
        SO101ReachEnv({"is_dummy": True, "camera_reopen_attempts": attempts})


def test_so101_camera_failure_uses_camera_retry_policy():
    """Let BaseCamera own retries instead of keeping a second stale cache."""
    from rlinf.envs.real.so101.base import SO101Env

    env = SO101Env.__new__(SO101Env)
    env.config = SimpleNamespace(camera_max_age=0.5, camera_reopen_attempts=5)
    env._logger = SimpleNamespace(warning=lambda *args, **kwargs: None)
    env.observation_space = gym.spaces.Dict(
        {
            "frames": gym.spaces.Dict(
                {"wrist_1": gym.spaces.Box(0, 255, shape=(4, 4, 3), dtype=np.uint8)}
            )
        }
    )

    class Camera:
        name = "wrist_1"

        def __init__(self):
            self.calls = []

        def get_frame(self, **kwargs):
            self.calls.append(kwargs)
            raise __import__("queue").Empty

    camera = Camera()
    env._cameras = [camera]

    with pytest.raises(RuntimeError, match="camera_max_age=0.500s"):
        env._get_camera_frames()
    assert camera.calls == [{"timeout": 0.5, "attempts": 5, "max_age": 0.5}]


def test_so101_close_keeps_robot_for_a_retry_after_cleanup_failure():
    from rlinf.envs.real.so101.base import SO101Env

    class Robot:
        def __init__(self):
            self.calls = 0

        def disconnect(self):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("disconnect failed")

    env = SO101Env.__new__(SO101Env)
    env._closed = False
    env._cameras = []
    env.robot = Robot()

    with pytest.raises(RuntimeError, match="disconnect failed"):
        env.close()
    assert env.robot is not None
    assert not env._closed

    env.close()
    assert env.robot is None
    assert env._closed


def test_dual_franka_reads_depth_beside_each_frame():
    """Both arms' cameras report depth through the same reading as the frame.

    The dual env reads each camera on its own so a stalled one cannot stall
    the control loop, which is why depth has to arrive on that path too.
    """
    near, far = 0.5, 1.5

    class _Camera:
        def __init__(self, with_depth):
            self.timeouts = []
            self._with_depth = with_depth

        def get_observation(self, timeout=5, attempts=1, wait=0.0):
            self.timeouts.append(timeout)
            frame = np.zeros((8, 8, 3), dtype=np.uint8)
            if not self._with_depth:
                return {"frame": frame}
            # The near/far step sits off the resize grid so an averaging
            # resample would show up as a distance nothing measured.
            depth = np.full((8, 8), far, dtype=np.float32)
            depth[:, :3] = near
            return {"frame": frame, "depth": depth}

    def read(with_depth):
        env = DualFrankaJointEnv.__new__(DualFrankaJointEnv)
        camera = _Camera(with_depth)
        env._cameras = {"left_wrist_0_rgb": camera}
        env._last_camera_frame = {}
        env._logger = SimpleNamespace(error=lambda *args, **kwargs: None)
        env.camera_player = SimpleNamespace(put_frame=lambda frames: None)
        env.observation_space = gym.spaces.Dict(
            {
                "frames": gym.spaces.Dict(
                    {
                        "left_wrist_0_rgb": gym.spaces.Box(
                            0, 255, shape=(4, 4, 3), dtype=np.uint8
                        )
                    }
                )
            }
        )
        return camera, env._get_camera_observation()

    camera, (frames, depths) = read(with_depth=False)
    assert frames["left_wrist_0_rgb"].shape == (4, 4, 3)
    assert depths == {}
    # Read on the control period, not the default timeout, so a stalled
    # camera falls back to its last reading instead of holding the loop.
    assert camera.timeouts == [0.5]

    _, (frames, depths) = read(with_depth=True)
    depth = depths["left_wrist_0_rgb"]
    assert depth.shape == (4, 4)
    # Nearest resampling keeps every pixel at a measured distance.
    distances = np.unique(depth)
    assert len(distances) == 2
    assert np.allclose(distances, [near, far])


def test_dual_franka_declares_depth_only_where_a_camera_captures_it():
    """The depth space follows the cameras, so a rig without one is unchanged."""

    def camera_spaces(enable_camera_depth):
        env = DualFrankaJointEnv.__new__(DualFrankaJointEnv)
        env.hardware = DualFrankaConfig(
            node_rank=0, base_camera_serials=["dummy"], camera_type="realsense"
        )
        env.config = SimpleNamespace(enable_camera_depth=enable_camera_depth)
        return env._build_camera_spaces()

    assert set(camera_spaces(False)) == {"frames"}

    spaces = camera_spaces(True)
    assert set(spaces) == {"frames", "depths"}
    depth_space = spaces["depths"]["base_0_rgb"]
    assert depth_space.shape == spaces["frames"]["base_0_rgb"].shape[:2]
    assert depth_space.dtype == np.float32


def test_dual_franka_runs_independent_arm_calls_concurrently():
    env = DualFrankaJointEnv.__new__(DualFrankaJointEnv)
    env._arm_executors = (
        ThreadPoolExecutor(max_workers=1),
        ThreadPoolExecutor(max_workers=1),
    )
    rendezvous = threading.Barrier(2)

    def call(side):
        rendezvous.wait(timeout=1.0)
        return side

    try:
        assert env._run_arm_calls(lambda: call("left"), lambda: call("right")) == (
            "left",
            "right",
        )
    finally:
        for executor in env._arm_executors:
            executor.shutdown(wait=True)


def test_dual_franka_applies_a_tasks_compliance_to_both_arms():
    env = DualFrankaJointEnv.__new__(DualFrankaJointEnv)
    env.config = SimpleNamespace(compliance_param={"translational_stiffness": 800})
    env._arm_executors = (
        ThreadPoolExecutor(max_workers=1),
        ThreadPoolExecutor(max_workers=1),
    )

    class Arm:
        def __init__(self):
            self.applied = None

        def reconfigure_compliance_params(self, params):
            self.applied = params

    env._left_arm, env._right_arm = Arm(), Arm()
    try:
        env._reconfigure_compliance()
    finally:
        for executor in env._arm_executors:
            executor.shutdown(wait=True)

    assert env._left_arm.applied == {"translational_stiffness": 800}
    assert env._right_arm.applied == {"translational_stiffness": 800}


def test_dual_franka_does_not_wait_for_gripper_motion():
    env = DualFrankaJointEnv.__new__(DualFrankaJointEnv)
    env.config = SimpleNamespace(binary_gripper_threshold=0.5)
    env._logger = SimpleNamespace(warning=lambda *args, **kwargs: None)
    env._arm_executors = (
        ThreadPoolExecutor(max_workers=1),
        ThreadPoolExecutor(max_workers=1),
    )
    entered = threading.Event()
    release = threading.Event()

    class Hand:
        is_open = True

        def close(self):
            entered.set()
            assert release.wait(timeout=1.0)

    try:
        changed = env._gripper_action(0, Hand(), -1.0)
        assert changed
        assert entered.wait(timeout=1.0)
        assert not release.is_set(), "the control loop must not wait for the gripper"
    finally:
        release.set()
        for executor in env._arm_executors:
            executor.shutdown(wait=True)


def test_franka_reward_model_waits_for_the_worker_result():
    class Work:
        def wait(self):
            return [np.array([0.75], dtype=np.float32)]

    env = FrankaEnv.__new__(FrankaEnv)
    env.config = SimpleNamespace(reward_image_key=None)
    env._reward_worker = SimpleNamespace(compute_reward=lambda _batch: Work())

    reward = env._compute_reward_model(
        {"frames": {"wrist_1": np.zeros((4, 4, 3), dtype=np.uint8)}}
    )

    assert reward == pytest.approx(0.75)


def test_direct_gello_stream_keeps_both_arm_commands_concurrent():
    from rlinf.envs.real.wrappers.teleop.adapters import DualGelloJointStream

    rendezvous = threading.Barrier(2)

    class Controller:
        def move_joints(self, _target):
            rendezvous.wait(timeout=1.0)

    class Leader:
        ready = True

        def get_observation(self):
            return {"joint_position": np.zeros(7), "grip": np.zeros(1)}

    env = DualFrankaJointEnv.__new__(DualFrankaJointEnv)
    env._left_ctrl = Controller()
    env._right_ctrl = Controller()
    env._arm_executors = (
        ThreadPoolExecutor(max_workers=1),
        ThreadPoolExecutor(max_workers=1),
    )
    streamer = DualGelloJointStream(
        Leader(), Leader(), gripper_enabled=False, direct_stream=False
    )

    try:
        streamer.stream_once(env)
    finally:
        for executor in env._arm_executors:
            executor.shutdown(wait=True)


class FakeEnv(gym.Env):
    """Record actions passed to ``step``."""

    def __init__(self) -> None:
        self.stepped: list[np.ndarray] = []
        self.reset_calls = 0
        self.closed = False

    def step(self, action):
        self.stepped.append(np.asarray(action))
        return {"obs": 1}, 0.0, False, False, {}

    def reset(self, **kwargs):
        self.reset_calls += 1
        return {"obs": 1}, {}

    def close(self):
        self.closed = True


class ScriptedDevice(TeleopDevice):
    """Return one scripted sample per read."""

    def __init__(self, samples: list[TeleopSample]) -> None:
        self.samples = list(samples)
        self.reads = 0
        self.resets = 0
        self.closed = False
        self.before_steps = 0
        self.fallback_action: Optional[np.ndarray] = None

    def read(self, env: Any, policy_action: np.ndarray) -> TeleopSample:
        sample = self.samples[min(self.reads, len(self.samples) - 1)]
        self.reads += 1
        return sample

    def reset(self, env: Any) -> None:
        self.resets += 1

    def before_step(self, env: Any) -> None:
        self.before_steps += 1

    def fallback(self, env: Any, policy_action: np.ndarray) -> np.ndarray:
        if self.fallback_action is not None:
            return self.fallback_action
        return policy_action

    def close(self) -> None:
        self.closed = True


POLICY = np.array([0.0, 0.0, 0.0])


EXPERT = np.array([1.0, 1.0, 1.0])


def test_active_sample_replaces_the_policy_action():
    env = FakeEnv()
    wrapper = TeleopIntervention(
        env, ScriptedDevice([TeleopSample(action=EXPERT, active=True)])
    )

    _, _, _, _, info = wrapper.step(POLICY)

    assert np.array_equal(env.stepped[0], EXPERT)
    assert np.array_equal(info["intervene_action"], EXPERT)


def test_inactive_device_leaves_the_policy_action_alone():
    env = FakeEnv()
    wrapper = TeleopIntervention(
        env, ScriptedDevice([TeleopSample(action=None, active=False)])
    )

    _, _, _, _, info = wrapper.step(POLICY)

    assert np.array_equal(env.stepped[0], POLICY)
    assert "intervene_action" not in info


def test_control_is_held_between_samples_then_released():
    env = FakeEnv()
    device = ScriptedDevice(
        [
            TeleopSample(action=EXPERT, active=True),
            TeleopSample(action=EXPERT, active=False),
        ]
    )
    wrapper = TeleopIntervention(env, device)

    wrapper.step(POLICY)  # Operator moves.
    wrapper.step(POLICY)  # Quiet sample within the hold window.
    assert np.array_equal(env.stepped[1], EXPERT)

    device.timeout = 0.0  # Hold window expires.
    wrapper.step(POLICY)
    assert np.array_equal(env.stepped[2], POLICY)


class _StubDevice:
    """A teleop device that reads nothing, for arbitration tests.

    Stands in for the parts of the device contract the group touches, so a
    test can supply only the mapping it wants to exercise.
    """

    NEEDS = ()
    CLIPS_TO_ACTION_SPACE = False
    APPLIES_WHILE_IDLE = False
    HOLD_WINDOW = None
    is_connected = True

    def get_observation(self):
        return {}

    def publish(self, reading):
        return {}

    def hold(self, context):
        return {}

    def on_action_chunk_begin(self):
        pass

    def on_reset(self, context=None):
        pass

    def connect(self):
        pass

    def disconnect(self):
        pass

    def drive(self, context, reading=None):
        if reading is None:
            reading = self.get_observation()
        return self.action(reading, context)


def test_an_unfilled_part_keeps_the_policy_action():
    import numpy as np

    from rlinf.envs.real.wrappers.teleop.composed import ComposedTeleop
    from rlinf.robotics.actions import ActionKind
    from rlinf.robotics.parts.teleop import TeleopEntry, TeleopGroup

    class Fixed(_StubDevice):
        PRODUCES = {"hand": ActionKind.HAND}

        def action(self, reading, context):
            from rlinf.robotics.parts.teleop import TeleopAction

            return TeleopAction(parts={"hand": np.full(6, 0.5)}, driving=True)

    layout = {"arm": slice(0, 6), "hand": slice(6, 12)}
    group = TeleopGroup(
        [TeleopEntry(Fixed())],
        available={"arm": ActionKind.CARTESIAN_DELTA, "hand": ActionKind.HAND},
    )
    device = ComposedTeleop(group, layout)

    policy = np.arange(12, dtype=np.float64)
    sample = device.read(_FakeLayoutEnv(), policy)

    assert np.allclose(sample.action[:6], policy[:6])  # Arm remains policy-driven.
    assert np.allclose(sample.action[6:], 0.5)  # Glove controls the hand.


def test_an_idle_glove_keeps_its_hand_pose_without_claiming_the_arm():
    from rlinf.envs.real.wrappers.teleop.composed import ComposedTeleop
    from rlinf.robotics.actions import ActionKind
    from rlinf.robotics.parts.teleop import TeleopAction, TeleopEntry, TeleopGroup

    class HeldHand(_StubDevice):
        PRODUCES = {"hand": ActionKind.HAND}
        APPLIES_WHILE_IDLE = True

        def action(self, reading, context):
            return TeleopAction(parts={"hand": np.full(6, 0.5)}, driving=False)

    layout = {"arm": slice(0, 6), "hand": slice(6, 12)}
    group = TeleopGroup(
        [TeleopEntry(HeldHand())],
        available={"arm": ActionKind.CARTESIAN_DELTA, "hand": ActionKind.HAND},
    )
    policy = np.arange(12, dtype=np.float64)
    sample = ComposedTeleop(group, layout).read(_FakeLayoutEnv(), policy)
    env = FakeEnv()

    _, _, _, _, info = TeleopIntervention(env, ScriptedDevice([sample])).step(policy)

    assert np.allclose(env.stepped[0][:6], policy[:6])
    assert np.allclose(env.stepped[0][6:], 0.5)
    assert "intervene_action" not in info


class _FakeLayoutEnv:
    """Provide the attributes required by teleoperation layout tests."""

    unwrapped = None

    def get_wrapper_attr(self, name):
        raise AttributeError(name)


def test_mark_flag_is_opt_in():
    sample = TeleopSample(action=EXPERT, active=True)

    plain = TeleopIntervention(FakeEnv(), ScriptedDevice([sample]))
    flagged = TeleopIntervention(FakeEnv(), ScriptedDevice([sample]), mark_flag=True)

    assert "intervene_flag" not in plain.step(POLICY)[4]
    assert flagged.step(POLICY)[4]["intervene_flag"] == np.ones(1)


def test_device_info_reaches_the_step_info():
    env = FakeEnv()
    wrapper = TeleopIntervention(
        env,
        ScriptedDevice([TeleopSample(action=EXPERT, active=True, info={"left": True})]),
    )

    assert wrapper.step(POLICY)[4]["left"] is True


def test_reset_resyncs_the_device_and_drops_the_hold():
    env = FakeEnv()
    device = ScriptedDevice(
        [
            TeleopSample(action=EXPERT, active=True),
            TeleopSample(action=EXPERT, active=False),
        ]
    )
    wrapper = TeleopIntervention(env, device)

    wrapper.step(POLICY)
    assert wrapper.intervening

    wrapper.reset()

    assert device.resets == 1
    assert env.reset_calls == 1
    assert not wrapper.intervening


def test_close_releases_the_device_before_the_env():
    env = FakeEnv()
    device = ScriptedDevice([TeleopSample(action=None, active=False)])
    wrapper = TeleopIntervention(env, device)

    wrapper.close()

    assert device.closed
    assert env.closed


def test_before_step_runs_ahead_of_the_env():
    env = FakeEnv()
    device = ScriptedDevice([TeleopSample(action=None, active=False)])
    wrapper = TeleopIntervention(env, device)

    wrapper.step(POLICY)

    assert device.before_steps == 1


def test_read_is_abstract():
    with pytest.raises(TypeError):
        TeleopDevice()


SINGLE_ARM = ("spacemouse", "gello", "pico")


def test_retired_single_key_still_selects_its_device_and_warns():
    with pytest.warns(DeprecationWarning, match="'teleop_device' is retired"):
        device = resolve_teleop_device({"teleop_device": "gello"}, supported=SINGLE_ARM)

    assert device == "gello"


def test_missing_config_falls_back_to_the_default():
    assert resolve_teleop_device({}, supported=SINGLE_ARM) == NO_DEVICE
    assert (
        resolve_teleop_device({}, supported=SINGLE_ARM, default="spacemouse")
        == "spacemouse"
    )


def test_retired_boolean_still_selects_its_device_and_warns():
    with pytest.warns(DeprecationWarning, match="use_pico"):
        device = resolve_teleop_device({"use_pico": True}, supported=SINGLE_ARM)

    assert device == "pico"


def test_all_retired_booleans_off_means_no_device():
    with pytest.warns(DeprecationWarning):
        device = resolve_teleop_device(
            {"use_spacemouse": False, "use_gello": False},
            supported=SINGLE_ARM,
            default="spacemouse",
        )

    assert device == NO_DEVICE


def test_two_retired_booleans_on_is_an_error():
    with pytest.raises(ValueError, match="Only one teleop device"):
        resolve_teleop_device(
            {"use_spacemouse": True, "use_pico": True}, supported=SINGLE_ARM
        )


def test_disagreeing_old_and_new_keys_are_refused():
    with pytest.raises(ValueError, match="cannot be reconciled"):
        resolve_teleop_device(
            {"teleop_device": "pico", "use_spacemouse": True},
            supported=SINGLE_ARM,
        )


def test_agreeing_old_and_new_keys_only_warn():
    with pytest.warns(DeprecationWarning, match="redundant"):
        device = resolve_teleop_device(
            {"teleop_device": "pico", "use_pico": True}, supported=SINGLE_ARM
        )

    assert device == "pico"


def test_device_the_env_cannot_drive_is_refused():
    with pytest.raises(ValueError, match="Unsupported teleop device"):
        resolve_teleop_device(
            {"teleop_device": "spacemouse"}, supported=("gello_joint", "pico")
        )


def test_none_is_always_allowed():
    with pytest.warns(DeprecationWarning):
        device = resolve_teleop_device({"teleop_device": "none"}, supported=("pico",))

    assert device == NO_DEVICE


def test_shipped_configs_use_the_new_key():
    roots = [_ROOT / "examples", _ROOT / "evaluations", _ROOT / "tests"]
    offenders = []
    for root in roots:
        for path in root.rglob("*.yaml"):
            for number, line in enumerate(path.read_text().splitlines(), 1):
                stripped = line.strip()
                if stripped.startswith("#"):
                    continue
                if any(
                    stripped.startswith(f"{flag}:")
                    for flag in (
                        "teleop_device",
                        "use_spacemouse",
                        "use_gello",
                        "use_gello_joint",
                        "use_pico",
                    )
                ):
                    offenders.append(f"{path.relative_to(_ROOT)}:{number}")

    assert offenders == []


_REAL = _ROOT / "rlinf" / "envs" / "real"


_ROBOTS = ("franka", "dosw1", "gim_arm", "xsquare")


EXPECTED_IDS = {
    "FrankaEnv-v1",
    "PegInsertionEnv-v1",
    "FrankaBinRelocationEnv-v1",
    "BottleEnv-v1",
    "DexpnpEnv-v1",
    "DualFrankaJointEnv-v1",
    "DualFrankaTCPEnv-v1",
    "DOSW1PickEnv-v1",
    "ButtonEnv-v1",
    "GimArmPegInsertionEnv-v1",
}


def test_no_robot_keeps_a_tasks_subpackage():
    leftovers = [name for name in _ROBOTS if (_REAL / name / "tasks").exists()]

    assert leftovers == []


def test_every_robot_folder_has_a_base():
    missing = [name for name in _ROBOTS if not (_REAL / name / "base.py").exists()]

    assert missing == []


def test_all_task_ids_are_registered():
    from gymnasium.envs.registration import registry

    from rlinf.envs.real import RealWorldEnv

    assert RealWorldEnv is not None
    assert EXPECTED_IDS <= set(registry)


def test_every_entry_point_resolves():
    from gymnasium.envs.registration import registry

    from rlinf.envs.real import RealWorldEnv

    assert RealWorldEnv is not None
    unresolved = []
    for env_id in sorted(EXPECTED_IDS):
        entry_point = registry[env_id].entry_point
        module_name, _, attribute = str(entry_point).partition(":")
        module = importlib.import_module(module_name)
        if getattr(module, attribute, None) is None:
            unresolved.append(f"{env_id} -> {entry_point}")

    assert unresolved == []


def test_task_tables_cover_the_wrapped_robots():
    from rlinf.envs.real import dosw1, franka, xsquare

    declared = set(franka.TASKS) | set(dosw1.TASKS) | set(xsquare.TASKS)

    # GimArm registers its environment class without a wrapper factory.
    assert declared == EXPECTED_IDS - {"GimArmPegInsertionEnv-v1"}


def test_pose_math_is_not_filed_under_a_robot():
    from rlinf.envs.real.utils import pose

    assert hasattr(pose, "construct_adjoint_matrix")
    assert not (_REAL / "franka" / "utils.py").exists()


def test_task_configs_state_only_their_compliance_deltas():
    from rlinf.envs.real.franka.base import COMPLIANCE_DEFAULTS
    from rlinf.envs.real.franka.bin_relocation import BinEnvConfig
    from rlinf.envs.real.franka.bottle import BottleConfig
    from rlinf.envs.real.franka.dex_pnp import DexpnpConfig
    from rlinf.envs.real.franka.peg_insertion import PegInsertionConfig

    deltas = {
        cls.__name__: {
            key
            for key, value in cls().compliance_param.items()
            if COMPLIANCE_DEFAULTS[key] != value
        }
        for cls in (PegInsertionConfig, BottleConfig, BinEnvConfig, DexpnpConfig)
    }

    # Every task receives the complete gain set after defaults are applied.
    for cls in (PegInsertionConfig, BottleConfig, BinEnvConfig, DexpnpConfig):
        assert set(cls().compliance_param) == set(COMPLIANCE_DEFAULTS)
    assert {name: len(keys) for name, keys in deltas.items()} == {
        "PegInsertionConfig": 1,
        "BottleConfig": 8,
        "BinEnvConfig": 11,
        "DexpnpConfig": 6,
    }


def test_unknown_compliance_gain_is_refused():
    import pytest

    from rlinf.envs.real.franka.base import compliance

    with pytest.raises(KeyError, match="Unknown compliance gains"):
        compliance(translational_stifness=1000)


# Wrapper families


def test_wrappers_are_split_by_what_they_change():
    real = _ROOT / "rlinf" / "envs" / "real"
    wrappers = real / "wrappers"

    assert wrappers.is_dir(), "the three families live under one parent"
    for family in ("teleop", "transforms", "episode"):
        assert (wrappers / family / "__init__.py").exists(), family

    # Top-level modules contain robot packages and shared environment machinery.
    loose = sorted(
        path.stem for path in real.glob("*.py") if path.name != "__init__.py"
    )
    assert loose == ["env", "registry", "venv"], loose


def test_no_teleop_wrapper_is_left_outside_teleop():
    real = _ROOT / "rlinf" / "envs" / "real"
    strays = sorted(
        path.name
        for family in ("transforms", "episode")
        for path in (real / "wrappers" / family).glob("*.py")
        if "intervention" in path.name and "leader_follower" not in path.name
    )

    assert strays == []


def test_a_held_button_device_does_not_keep_control_after_release():
    from rlinf.robotics.parts.teleop import Pico, PicoTcp

    assert Pico.HOLD_WINDOW == 0.0
    assert PicoTcp.HOLD_WINDOW == 0.0


def test_streaming_device_lifecycle_without_hardware():
    from rlinf.envs.real.wrappers.teleop.intervention import TeleopSample
    from rlinf.envs.real.wrappers.teleop.streaming import TeleopStreamer

    ticks = []

    class Fake(TeleopStreamer):
        def read(self, env, policy_action):
            return TeleopSample(action=None, active=False)

        def stream_once(self, env):
            ticks.append(1)

    device = Fake(period=0.001, enabled=True)
    device.before_reset(None, {})
    device.reset(None)
    device.after_reset(None)
    deadline = time.monotonic() + 1.0
    while not ticks and time.monotonic() < deadline:
        time.sleep(0.01)
    assert ticks, "stream thread never ran"
    assert device.streaming

    device.close()

    assert not device.streaming


# Keyboard sessions


def test_keyboard_reopens_its_stable_path_after_a_connection_reset(monkeypatch, caplog):
    """A reset drops stale edges and resumes reading from the selected keyboard."""
    from collections import deque

    from rlinf.envs.real.wrappers.episode import keyboard

    class Finished(BaseException):
        pass

    class Device:
        path = "/dev/input/event9"

        def __init__(self, failed):
            self.failed = failed

        def read_loop(self):
            if self.failed:
                raise OSError(errno.ECONNRESET, "Connection reset")
            yield SimpleNamespace(type=1, code=30, value=1)
            raise Finished

        def capabilities(self, verbose=False):
            return {1: [30, 48, 46, 16]}

        def close(self):
            pass

    listener = object.__new__(keyboard.KeyboardListener)
    listener._device_path = "/dev/input/by-id/test-keyboard"
    listener._ecodes = SimpleNamespace(
        EV_KEY=1,
        KEY_A=30,
        KEY_B=48,
        KEY_C=46,
        KEY_Q=16,
        bytype={1: {30: "KEY_A"}},
    )
    listener.state_lock = threading.Lock()
    listener.latest_data = {"key": "c"}
    listener._press_events = deque(["c"])
    listener.device = Device(failed=True)
    opened = []

    def reopen(path):
        opened.append(path)
        if len(opened) <= 2:
            raise PermissionError(errno.EACCES, "Permission denied", path)
        return Device(failed=False)

    listener._input_device_cls = reopen
    monkeypatch.setattr(keyboard.time, "sleep", lambda _: None)
    with pytest.raises(Finished):
        listener._listen_loop()
    assert opened == ["/dev/input/by-id/test-keyboard"] * 3
    warnings = [r.getMessage() for r in caplog.records if "Cannot reopen" in r.msg]
    assert len(warnings) == 1
    assert opened[0] in warnings[0] and "Permission denied" in warnings[0]
    assert listener.pop_pressed_keys() == ["a"]


def _mock_keyboard(monkeypatch, queued=()):
    """Replay queued batches in place of a physical keyboard."""
    from rlinf.envs.real.wrappers.episode import session as session_module

    class FakeListener:
        def __init__(self, device=None):
            self.batches = list(queued)

        def pop_pressed_keys(self):
            return self.batches.pop(0) if self.batches else []

        def get_key(self):
            batch = self.pop_pressed_keys()
            return batch[0] if batch else None

    monkeypatch.setattr(session_module, "KeyboardListener", FakeListener)


def _keyboard_session(monkeypatch, queued):
    from rlinf.envs.real.wrappers.episode.session import KeyboardSession

    _mock_keyboard(monkeypatch, queued)

    class Env(gym.Env):
        def __init__(self):
            self.resets = 0

        def reset(self, seed=None, options=None):
            self.resets += 1
            return {}, {}

        def step(self, action):
            return {}, 0.0, False, False, {}

    return KeyboardSession(Env())


def test_repeat_presses_within_the_debounce_window_are_dropped(monkeypatch):
    session = _keyboard_session(monkeypatch, [["a"], ["a"], ["b"]])

    assert list(session.presses()) == ["a"]
    assert list(session.presses()) == []  # Same key within the debounce window.
    assert list(session.presses()) == ["b"]  # A different key is accepted.


def test_presses_queued_between_episodes_do_not_leak(monkeypatch):
    session = _keyboard_session(monkeypatch, [["c"], ["a"]])

    session.reset()

    assert session.env.resets == 1
    assert list(session.presses()) == ["a"]  # The queued key was drained.


def test_start_end_c_sets_success_so_collect_episode_can_flush(monkeypatch):
    from rlinf.envs.real.wrappers.episode.start_end import KeyboardStartEndWrapper

    _mock_keyboard(monkeypatch, [["a"], ["c"]])

    class Env(gym.Env):
        def reset(self, seed=None, options=None):
            return {}, {}

        def step(self, action):
            return {}, 0.0, False, False, {}

    env = KeyboardStartEndWrapper(Env())
    _, _, terminated, _, info = env.step(None)
    assert info["keyboard_event"] == "start"
    assert terminated is False
    assert not info.get("success")

    _, reward, terminated, _, info = env.step(None)
    assert info["keyboard_event"] == "end_success"
    assert info["success"] is True
    assert reward == 1.0
    assert terminated is True


def test_so101_start_end_preserves_abort_lockout_and_episode_accounting(monkeypatch):
    from rlinf.envs.real.so101.wrappers import SO101StartEndWrapper

    class Env(gym.Env):
        def __init__(self):
            self.actions = []

        def reset(self, seed=None, options=None):
            return {}, {}

        def get_hold_action(self, action):
            return np.full_like(action, -1.0)

        def step(self, action):
            self.actions.append(action)
            return {}, 0.25, False, False, {}

    _mock_keyboard(monkeypatch, [[], ["a"], ["a"], ["a"], ["a"], ["c"]])
    env = SO101StartEndWrapper(Env())
    env.DEBOUNCE_S = 0.0
    env.reset()

    _, _, terminated, _, info = env.step(np.zeros(1))
    assert info["keyboard_event"] == "start"
    assert not terminated

    _, reward, terminated, _, info = env.step(np.zeros(1))
    assert info["keyboard_event"] is None
    assert not terminated
    assert reward == 0.0
    assert env._recording

    env.ABORT_LOCKOUT_S = 0.0
    _, reward, terminated, _, info = env.step(np.zeros(1))
    assert info["keyboard_event"] == "abort"
    assert terminated
    assert reward == 0.0
    assert info["pre_record"]
    assert info["episode_discarded"] is True

    _, reward, terminated, _, info = env.step(np.zeros(1))
    assert info["keyboard_event"] == "start"
    assert not terminated
    _, reward, terminated, _, info = env.step(np.zeros(1))
    assert info["keyboard_event"] == "end_success"
    assert info["success"] is True
    assert terminated
    assert reward == 1.0
    assert info["pre_record"] is False
    np.testing.assert_array_equal(info["intervene_action"], [-1.0])
    assert info["intervene_flag"].item()


def test_so101_hold_bypasses_inner_teleop_intervention(monkeypatch):
    from rlinf.envs.real.so101.wrappers import SO101StartEndWrapper

    class Device(TeleopDevice):
        group = SimpleNamespace(devices=())

        def context_from(self, env):
            del env
            return {}

        def read(self, env, policy_action):
            del env, policy_action
            return TeleopSample(np.array([9.0]), active=True)

        def get_hold_action(self, env, fallback_action=None):
            del env, fallback_action
            return np.array([7.0])

    class Env(gym.Env):
        def __init__(self):
            self.actions = []

        def reset(self, seed=None, options=None):
            return {}, {}

        def step(self, action):
            self.actions.append(np.asarray(action).copy())
            return {}, 0.0, False, False, {}

    _mock_keyboard(monkeypatch)
    inner = Env()
    wrapper = SO101StartEndWrapper(TeleopIntervention(inner, Device()))
    wrapper.reset()
    _, _, _, _, info = wrapper.step(np.array([1.0]))
    np.testing.assert_array_equal(inner.actions, [[7.0]])
    np.testing.assert_array_equal(info["intervene_action"], [7.0])
    assert bool(info["intervene_flag"][0])


def test_so101_idle_leader_hold_is_recorded_as_the_executed_action(monkeypatch):
    from rlinf.data.schema.embodied_types import LeRobotFrame
    from rlinf.envs.real.so101.wrappers import SO101StartEndWrapper

    idle_action = np.array([0.2, -0.3, 0.4, 0.5, -0.6, 0.7])

    class Device(TeleopDevice):
        group = SimpleNamespace(devices=())

        def context_from(self, env):
            del env
            return {}

        def get_hold_action(self, env, fallback_action=None):
            return idle_action

        def read(self, env, policy_action):
            del env, policy_action
            return TeleopSample(
                idle_action,
                active=False,
                apply_when_inactive=True,
                info={"so101_idle_hold_action": idle_action},
            )

    class Env(gym.Env):
        def __init__(self):
            super().__init__()
            self.actions = []

        def reset(self, seed=None, options=None):
            return {"states": np.zeros(6), "task_descriptions": "test"}, {}

        def step(self, action):
            self.actions.append(np.asarray(action).copy())
            return (
                {"states": np.zeros(6), "task_descriptions": "test"},
                0.0,
                False,
                False,
                {},
            )

    _mock_keyboard(monkeypatch, [[], ["a"], []])
    env = Env()
    wrapper = SO101StartEndWrapper(TeleopIntervention(env, Device()))
    wrapper.DEBOUNCE_S = 0.0
    wrapper.reset()
    wrapper.step(np.zeros(6))
    wrapper.step(np.zeros(6))

    obs, _, _, _, info = wrapper.step(np.zeros(6))

    np.testing.assert_array_equal(env.actions[-1], idle_action)
    np.testing.assert_array_equal(info["intervene_action"], idle_action)
    assert bool(info["intervene_flag"][0])
    frame = LeRobotFrame.from_step(
        observation=obs,
        action=np.zeros(6),
        info=info,
        segment_id=0,
        action_dim=6,
    )
    assert frame is not None
    np.testing.assert_array_equal(frame.action, idle_action.astype(np.float32))


def test_so101_hg_dagger_selects_its_episode_wrapper():
    """Select the HG-DAgger wrapper from the SO-101 environment config."""
    from rlinf.envs.real.so101.base import SO101Env
    from rlinf.envs.real.so101.wrappers import SO101HGDAggerWrapper

    env = SimpleNamespace(config=SimpleNamespace(is_dummy=False))

    assert SO101Env.episode_wrappers(env, {"so101_episode_wrapper": "hg_dagger"}) == (
        SO101HGDAggerWrapper,
    )


def test_realworld_env_exposes_optional_wrapper_smooth_control_state(so101_hg_dagger):
    """Forward the SO-101 wrapper's next-chunk decision."""
    from rlinf.envs.real.env import RealWorldEnv

    wrapper, _, _ = so101_hg_dagger
    env = object.__new__(RealWorldEnv)
    env.env = SimpleNamespace(envs=[wrapper])
    wrapper.listener.batches = [["a"]]
    wrapper.step(np.zeros(1))
    assert env.smooth_intervention_active() is False
    wrapper.listener.batches = [["Key.space"]]
    assert env.smooth_intervention_active() is True


@pytest.mark.parametrize("timeout", [False, True], ids=["terminated", "truncated"])
@pytest.mark.parametrize("stop_chunk", [True, False])
def test_realworld_chunk_retains_the_actual_terminal_step(timeout, stop_chunk):
    """Only explicit stop requests shorten the chunk and preserve the terminal step."""
    from rlinf.data.schema.embodied_trajectory import LeRobotEpisodeAccumulator
    from rlinf.envs.real.env import RealWorldEnv

    env = object.__new__(RealWorldEnv)
    env.num_envs = 1
    env.auto_reset = True
    env.ignore_terminations = False
    env.use_fixed_reset_state_ids = False
    env._notify_action_chunk_begin = lambda: None
    results = iter(
        (
            {"states": torch.tensor([[float(i)]])},
            torch.tensor([float(i == 1)]),
            torch.tensor([i == 1 and not timeout]),
            torch.tensor([i == 1 and timeout]),
            {
                "success": i == 1,
                "end_action_chunk": stop_chunk and i == 1,
                "intervene_action": torch.tensor([[2.0]]),
                "intervene_flag": torch.tensor([True]),
            },
        )
        for i in range(2 if stop_chunk else 4)
    )
    env.step = lambda *args, **kwargs: next(results)
    env.reset = lambda **kwargs: ({"states": torch.tensor([[99.0]])}, {})
    obs, _, term, trunc, infos = env.chunk_step(np.zeros((1, 4, 1)))
    assert term.tolist() == [[False, False, False, not timeout]]
    assert trunc.tolist() == [[False, False, False, timeout]]
    if not stop_chunk:
        assert infos[-1]["final_observation"]["states"].item() == 3
        assert "valid_action_mask" not in infos[-1]
        return
    assert bool(infos[-1]["final_info"]["success"])
    assert infos[-1]["final_observation"]["states"].item() == 1
    assert infos[-1]["valid_action_mask"].tolist() == [[True, True, False, False]]
    assert infos[-1]["final_info"]["intervene_flag"].tolist() == [
        [True, True, False, False]
    ]
    accumulator = LeRobotEpisodeAccumulator(
        num_envs=1, num_action_chunks=4, action_dim=1, only_success=True
    )
    accumulator.append_chunk_episode_data(
        policy_output=None,
        chunk_actions=np.zeros((1, 4, 1)),
        initial_observation={"states": torch.tensor([[-1.0]])},
        obs_list=obs,
        terminations=term,
        truncations=trunc,
        infos_list=infos,
        valid_action_mask=infos[-1]["valid_action_mask"],
    )
    episodes = accumulator.drain_episodes()
    if timeout:
        assert not episodes
    else:
        [episode] = episodes
        assert [frame["state"].item() for frame in episode] == [-1.0, 0.0]


@pytest.fixture
def so101_hg_dagger(monkeypatch):
    from rlinf.envs.real.so101.wrappers import SO101HGDAggerWrapper

    class Leader:
        manual_start_hold_seconds = 0.0

        def __init__(self):
            self.events = []

        def set_dagger_control_mode(self, mode):
            self.mode = mode
            self.events.append(mode)

        def align_to_follower(self, context):
            self.events.append("align")

        def release_for_manual(self, context):
            self.events.append("release")

        def hold_for_reset(self, context):
            self.events.append("hold")

    class Device(TeleopDevice):
        timeout = 0.0

        def __init__(self, leader):
            self.leader = leader
            self.group = SimpleNamespace(devices=(leader,))

        def context_from(self, env):
            del env
            return {}

        def read(self, env, policy_action):
            del env
            if self.leader.mode == "manual":
                return TeleopSample(np.full_like(policy_action, 7.0), active=True)
            return TeleopSample(None, active=False)

        def get_hold_action(self, env, fallback_action=None):
            del env
            return np.full_like(fallback_action, -1.0)

    class Env(gym.Env):
        def __init__(self):
            self.actions = []

        def hold_for_takeover(self):
            leader.events.append("hold_follower")

        def reset(self, seed=None, options=None):
            del seed, options
            return {}, {}

        def step(self, action):
            self.actions.append(np.asarray(action).copy())
            return {}, 0.0, False, False, {"executed_action": self.actions[-1]}

    _mock_keyboard(monkeypatch)
    inner = Env()
    leader = Leader()
    wrapper = SO101HGDAggerWrapper(TeleopIntervention(inner, Device(leader)))
    wrapper.DEBOUNCE_S = 0.0
    wrapper.reset()
    return wrapper, inner, leader


def test_so101_failed_hold_never_sends_a_policy_action(so101_hg_dagger):
    wrapper, inner, _ = so101_hg_dagger

    def failed_hold(env, fallback_action=None):
        raise AttributeError("missing follower pose")

    wrapper.env.device.get_hold_action = failed_hold
    with pytest.raises(AttributeError, match="missing follower pose"):
        wrapper.step(np.array([99.0]))
    assert not inner.actions


def test_so101_hg_dagger_switches_control_at_next_action_step(so101_hg_dagger):
    """Apply leader handovers before the next environment step."""
    from rlinf.data.schema.embodied_trajectory import LeRobotEpisodeAccumulator

    wrapper, inner, leader = so101_hg_dagger
    assert leader.mode == "policy"
    wrapper.listener.batches = [["a"]]

    _, _, _, _, started = wrapper.step(np.array([1.0]))
    assert started["keyboard_event"] == "start"
    assert leader.mode == "policy"
    assert not wrapper.smooth_intervention_active()

    _, _, _, _, queued = wrapper.step(np.array([2.0]))
    np.testing.assert_array_equal(inner.actions[-1], [-1.0])
    wrapper.listener.batches = [["Key.space"]]
    assert wrapper.smooth_intervention_active()
    assert leader.mode == "policy"

    _, _, _, _, manual = wrapper.step(np.array([3.0]))
    assert leader.mode == "manual"
    assert leader.events[-4:] == ["hold_follower", "align", "release", "manual"]
    assert manual["intervene_flag"].tolist() == [True]
    np.testing.assert_array_equal(inner.actions[-1], [7.0])

    wrapper.listener.batches = [["Key.space"]]
    _, _, _, _, returned = wrapper.step(np.array([4.0]))
    assert leader.mode == "policy"
    assert leader.events[-2:] == ["hold", "policy"]
    np.testing.assert_array_equal(inner.actions[-1], [-1.0])
    assert "intervene_action" not in returned
    assert "intervene_flag" not in returned

    _, _, _, _, next_policy = wrapper.step(np.array([5.0]))
    np.testing.assert_array_equal(inner.actions[-1], [-1.0])
    assert "intervene_action" not in next_policy
    assert "intervene_flag" not in next_policy
    assert not wrapper.smooth_intervention_active()

    wrapper.on_action_chunk_begin()
    _, _, _, _, resumed = wrapper.step(np.array([6.0]))
    np.testing.assert_array_equal(inner.actions[-1], [6.0])

    wrapper.listener.batches = [["c"]]
    _, _, terminated, truncated, closed = wrapper.step(np.array([7.0]))
    infos = [started, queued, manual, returned, next_policy, resumed, closed]
    accumulator = LeRobotEpisodeAccumulator(
        num_envs=1, num_action_chunks=len(infos), action_dim=1, only_success=True
    )
    accumulator.append_chunk_episode_data(
        policy_output=None,
        chunk_actions=np.arange(1, 8, dtype=np.float32).reshape(1, -1, 1),
        initial_observation={"states": np.array([[0.0]])},
        obs_list=[{"states": np.array([[i + 1.0]])} for i in range(len(infos))],
        terminations=np.array([[False] * 6 + [terminated]]),
        truncations=np.array([[False] * 6 + [truncated]]),
        infos_list=infos,
    )
    [episode] = accumulator.drain_episodes()
    np.testing.assert_array_equal(
        [frame["actions"] for frame in episode], inner.actions[1:-1]
    )
    assert [frame["intervene_flag"].item() for frame in episode] == [
        False,
        True,
        False,
        False,
        False,
    ]
    assert [frame["state"].item() for frame in episode] == [1, 2, 3, 4, 5]


@pytest.fixture
def manual_so101_hg_dagger(so101_hg_dagger):
    wrapper, inner, leader = so101_hg_dagger
    wrapper.listener.batches = [["a"]]

    wrapper.step(np.array([1.0]))
    wrapper.listener.batches = [["Key.space"]]
    assert wrapper.smooth_intervention_active()
    wrapper.on_action_chunk_begin()
    _, _, _, _, manual = wrapper.step(np.array([2.0]))
    assert manual["intervene_flag"].tolist() == [True]
    np.testing.assert_array_equal(inner.actions[-1], [7.0])

    return wrapper, inner, leader


@pytest.mark.parametrize(
    "smooth_enabled,handback_before_decision,expected_action",
    [
        pytest.param(True, True, 3.0, id="handback-before-inference-decision"),
        pytest.param(True, False, -1.0, id="handback-after-inference-skipped"),
        pytest.param(False, False, 3.0, id="inference-always-enabled"),
    ],
)
def test_so101_hg_dagger_handback_at_chunk_boundary(
    manual_so101_hg_dagger, smooth_enabled, handback_before_decision, expected_action
):
    wrapper, inner, leader = manual_so101_hg_dagger
    if handback_before_decision:
        wrapper.listener.batches = [["Key.space"]]
    skip_inference = smooth_enabled and wrapper.smooth_intervention_active()
    assert skip_inference == (smooth_enabled and not handback_before_decision)
    if not handback_before_decision:
        wrapper.listener.batches = [["Key.space"]]

    # Distinct values expose any execution of a supplied chunk after handback.
    action = np.array([99.0 if skip_inference else 3.0])
    wrapper.on_action_chunk_begin()
    for _ in range(2):
        _, _, _, _, info = wrapper.step(action)
        assert leader.mode == "policy"
        assert "intervene_action" not in info
        np.testing.assert_array_equal(inner.actions[-1], [expected_action])
    assert not wrapper.smooth_intervention_active()
    wrapper.on_action_chunk_begin()
    wrapper.step(np.array([4.0]))
    np.testing.assert_array_equal(inner.actions[-1], [4.0])


def test_so101_autonomous_episode_has_no_interventions(so101_hg_dagger):
    wrapper, inner, _ = so101_hg_dagger
    for keys in ([], ["a"], [], ["c"]):
        wrapper.listener.batches = [keys]
        _, _, done, _, info = wrapper.step(np.array([3.0]))
        assert "intervene_action" not in info and "intervene_flag" not in info
    assert done and info["success"]
    assert info["executed_action"] == inner.actions[-1]


def test_so101_hg_dagger_starts_only_after_physical_reset(manual_so101_hg_dagger):
    wrapper, inner, _ = manual_so101_hg_dagger

    def reset(**kwargs):
        wrapper.listener.batches.append(["a"])
        return {}, {}

    inner.reset = reset
    wrapper.reset()
    *_, info = wrapper.step(np.array([3.0]))
    assert info["keyboard_event"] is None
    np.testing.assert_array_equal(inner.actions[-1], [-1.0])
    wrapper.listener.batches = [["a"]]
    *_, info = wrapper.step(np.array([3.0]))
    assert info["keyboard_event"] == "start"
    wrapper.step(np.array([99.0]))
    np.testing.assert_array_equal(inner.actions[-1], [-1.0])
    wrapper.on_action_chunk_begin()
    wrapper.step(np.array([4.0]))
    np.testing.assert_array_equal(inner.actions[-1], [4.0])


def test_so101_hg_dagger_two_presses_cancel_before_handover(manual_so101_hg_dagger):
    wrapper, inner, leader = manual_so101_hg_dagger
    wrapper.DEBOUNCE_S = 0.2
    wrapper.drain()
    wrapper.listener.batches = [["Key.space", "Key.space"]]
    assert wrapper.smooth_intervention_active()
    wrapper.on_action_chunk_begin()
    wrapper.step(np.array([99.0]))
    assert leader.mode == "manual"
    np.testing.assert_array_equal(inner.actions[-1], [7.0])


@pytest.fixture
def policy_so101_hg_dagger(manual_so101_hg_dagger):
    wrapper, inner, leader = manual_so101_hg_dagger
    wrapper.listener.batches = [["Key.space"]]
    assert not wrapper.smooth_intervention_active()
    wrapper.on_action_chunk_begin()
    assert leader.mode == "policy"
    return wrapper, inner, leader


def test_so101_hg_dagger_cancels_takeover_after_inference_was_skipped(
    policy_so101_hg_dagger,
):
    wrapper, inner, leader = policy_so101_hg_dagger
    wrapper.listener.batches = [["Key.space"]]
    assert wrapper.smooth_intervention_active()
    wrapper.listener.batches = [["Key.space"]]
    wrapper.on_action_chunk_begin()
    wrapper.step(np.array([99.0]))
    assert leader.mode == "policy"
    np.testing.assert_array_equal(inner.actions[-1], [-1.0])
    assert not wrapper.smooth_intervention_active()
    wrapper.on_action_chunk_begin()
    wrapper.step(np.array([3.0]))
    np.testing.assert_array_equal(inner.actions[-1], [3.0])


@pytest.mark.parametrize("at_boundary", [False, True])
@pytest.mark.parametrize("key", ["a", "c", None])
def test_so101_hg_dagger_discards_only_space_pressed_during_alignment(
    policy_so101_hg_dagger,
    key,
    at_boundary,
):
    wrapper, inner, leader = policy_so101_hg_dagger
    wrapper.ABORT_LOCKOUT_S = 0
    pressed = ["Key.space"] if key is None else ["Key.space", key]
    if key is not None:
        leader.release_for_manual = lambda ctx: pytest.fail(
            "released after terminal key"
        )
    leader.align_to_follower = lambda context: wrapper.listener.batches.append(pressed)
    wrapper.listener.batches = [["Key.space"]]
    if at_boundary:
        assert wrapper.smooth_intervention_active()
        wrapper.on_action_chunk_begin()
    calls_before = len(inner.actions)
    _, _, done, _, info = wrapper.step(np.array([99.0]))
    if key is None:
        assert not done and leader.mode == "manual"
        np.testing.assert_array_equal(inner.actions[-1], [7.0])
    else:
        assert done and leader.mode == "policy"
        assert info["pre_record"] and "intervene_action" not in info
        assert len(inner.actions) == calls_before + 1
        assert info["keyboard_event"] == {"a": "abort", "c": "end_success"}[key]
        np.testing.assert_array_equal(inner.actions[-1], [-1.0])


@pytest.mark.parametrize("key", ["a", "c"])
def test_so101_hg_dagger_terminal_key_preempts_physical_alignment(
    policy_so101_hg_dagger,
    key,
):
    wrapper, inner, leader = policy_so101_hg_dagger
    wrapper.ABORT_LOCKOUT_S = 0
    leader.align_to_follower = lambda ctx: pytest.fail("aligned after terminal key")
    wrapper.listener.batches = [["Key.space", key]]
    wrapper.smooth_intervention_active()
    wrapper.on_action_chunk_begin()
    _, _, done, _, info = wrapper.step(np.array([99.0]))
    assert done and leader.mode == "policy"
    assert info["keyboard_event"] == {"a": "abort", "c": "end_success"}[key]
    np.testing.assert_array_equal(inner.actions[-1], [-1.0])


def test_so101_hg_dagger_abort_lockout_allows_takeover(
    policy_so101_hg_dagger, monkeypatch
):
    wrapper, inner, leader = policy_so101_hg_dagger
    now = time.monotonic() + 1
    wrapper.ABORT_LOCKOUT_S = 10
    monkeypatch.setattr(time, "monotonic", lambda: now)

    def align(context):
        nonlocal now
        now += wrapper.ABORT_LOCKOUT_S + 1

    leader.align_to_follower = align
    wrapper.listener.batches = [["Key.space", "a"]]
    assert wrapper.smooth_intervention_active()
    wrapper.on_action_chunk_begin()
    _, _, done, _, _ = wrapper.step(np.array([99.0]))
    assert not done and leader.mode == "manual"
    np.testing.assert_array_equal(inner.actions[-1], [7.0])


def test_so101_hg_dagger_success_hold_is_not_labeled_as_intervention(
    manual_so101_hg_dagger,
):
    wrapper, inner, leader = manual_so101_hg_dagger
    wrapper.listener.batches = [["c"]]
    _, reward, terminated, _, info = wrapper.step(np.array([2.0]))

    np.testing.assert_array_equal(inner.actions[-1], [-1.0])
    assert leader.mode == "policy"
    assert reward == 1.0
    assert terminated
    assert info["keyboard_event"] == "end_success"
    assert info["success"] is True
    assert info["pre_record"] is True
    assert "intervene_action" not in info
    assert "intervene_flag" not in info


def test_so101_hg_dagger_leader_uses_explicit_control_owner():
    """Route leader actions only while HG-DAgger assigns manual ownership."""
    from rlinf.robotics.parts.teleop import SO101Leader

    leader = SO101Leader(port="/dev/unused")
    joints = np.array([0.1, -0.2, 0.3, -0.4, 0.5])
    reading = {"joint_position": joints, "grip": np.array([0.25])}
    context = {"joint_positions": joints[None, :], "gripper_position": np.array([0.25])}

    leader.set_dagger_control_mode("policy")
    policy = leader.action(reading, context)
    assert not policy.driving
    assert policy.parts == {}

    leader.set_dagger_control_mode("manual")
    manual = leader.action(reading, context)
    assert manual.driving
    np.testing.assert_array_equal(manual.parts["arm"], joints)
    np.testing.assert_array_equal(manual.parts["end_effector"], [0.25])


def test_so101_hg_dagger_leader_aligns_to_follower_before_manual_handover():
    """Move the leader to the follower pose before manual control starts."""
    from robot_mocks import mocked_sdks

    from rlinf.robotics.parts.teleop import SO101Leader

    joints = np.array([[0.1, -0.2, 0.3, -0.4, 0.5]])
    context = {
        "joint_positions": joints,
        "gripper_open": np.array([0.25]),
        "reset_duration": 0.02,
        "reset_joint_speed": 10.0,
    }

    with mocked_sdks():
        leader = SO101Leader(port="/dev/mock-leader")
        leader.connect()
        try:
            leader.align_to_follower(context)
            assert leader._device.torque_enabled
            leader.release_for_manual(context)
            assert not leader._device.torque_enabled
            reading = leader.get_observation()
            np.testing.assert_allclose(reading["joint_position"], joints[0])
            np.testing.assert_allclose(reading["grip"], context["gripper_open"])
        finally:
            leader.disconnect()


def _so101_random_reset_stack(monkeypatch):
    from rlinf.envs.real.so101 import SO101ReachEnv
    from rlinf.envs.real.so101.wrappers import SO101StartEndWrapper
    from rlinf.envs.real.wrappers.teleop.composed import ComposedTeleop

    class Group:
        parts = ()

        def __init__(self):
            self.devices = (self,)
            self.targets = []

        def prepare_reset(self, context):
            self.targets.append(np.asarray(context["reset_joint_positions"]).copy())

        def reset(self, context):
            del context

        def abort_reset(self, context):
            del context

    _mock_keyboard(monkeypatch)
    inner = SO101ReachEnv(
        {
            "is_dummy": True,
            "target_joint_qpos": [0.0] * 5,
            "reset_joint_qpos": [0.2] * 5,
            "enable_random_reset": True,
            "random_joint_noise": 0.1,
        }
    )
    group = Group()
    teleop = ComposedTeleop(group, {})
    wrapper = SO101StartEndWrapper(TeleopIntervention(inner, teleop))
    return inner, wrapper, teleop, group


def test_so101_reset_builds_teleop_context_after_random_target(monkeypatch):
    inner, wrapper, _, group = _so101_random_reset_stack(monkeypatch)
    original_target = list(inner.config.reset_joint_qpos)

    wrapper.reset(seed=3)
    first_target = group.targets[-1]
    expected = np.clip(
        np.asarray(original_target) + np.random.default_rng(3).uniform(-0.1, 0.1, 5),
        inner.config.joint_limit_low,
        inner.config.joint_limit_high,
    )
    np.testing.assert_allclose(first_target, expected[None, :])
    assert inner.config.reset_joint_qpos == original_target
    assert inner.config.enable_random_reset is True

    wrapper.reset(seed=4)
    assert len(group.targets) == 2
    assert not np.allclose(group.targets[0], group.targets[1])
    assert inner.config.reset_joint_qpos == original_target

    inner.reset(seed=5)
    assert inner.config.reset_joint_qpos == original_target


def test_so101_random_reset_restores_config_after_context_failure(monkeypatch):
    inner, wrapper, teleop, group = _so101_random_reset_stack(monkeypatch)
    original_target = list(inner.config.reset_joint_qpos)

    def fail_context(env):
        del env
        raise RuntimeError("context unavailable")

    monkeypatch.setattr(teleop, "context_from", fail_context)
    with pytest.raises(RuntimeError, match="context unavailable"):
        wrapper.reset(seed=3)

    assert group.targets == []
    assert inner.config.reset_joint_qpos == original_target
    assert inner.config.enable_random_reset is True


@pytest.mark.parametrize(("key", "success"), [("b", False), ("c", True)])
@pytest.mark.parametrize("wait_for_reset", [False, True])
def test_eval_control_scores_only_the_operator_outcome(
    monkeypatch, key, success, wait_for_reset
):
    from rlinf.envs.real.wrappers import build_stack

    _mock_keyboard(monkeypatch, [[], ["a"], [], [key], ["a"]])

    class Env(gym.Env):
        config = SimpleNamespace(is_dummy=False)

        def reset(self, seed=None, options=None):
            return {}, {}

        def step(self, action):
            info = {"success": True, "intervene_action": action}
            return {"pose": 1}, 1.0, True, False, info

    cfg = {"keyboard_reward_wrapper": "eval_control", "auto_reset": True}
    if wait_for_reset:
        cfg["wait_for_reset_after_outcome"] = True
    env = build_stack(Env(), cfg)
    env.reset()
    _, reward, terminated, _, info = env.step(0.25)
    assert (reward, terminated, info["success"]) == (0.0, False, False)
    obs, reward, terminated, _, info = env.step(0.75)
    assert obs == {"pose": 1}
    assert info["intervene_action"] == 0.75
    assert info["eval_result"] == ("success" if success else "failure")
    assert (reward, terminated, info["success"]) == (float(success), True, success)
    assert env.step(0.5)[-1]["eval_event"] == (None if wait_for_reset else "start")
    assert env.step(0.5)[-1].get("intervene_action") == (
        None if wait_for_reset else 0.5
    )


def test_eval_control_idle_wait_steps_so_pico_can_move(monkeypatch):
    import numpy as np
    from gymnasium import spaces

    from rlinf.envs.real.wrappers.episode import session as session_module
    from rlinf.envs.real.wrappers.episode.eval_control import KeyboardEvalControlWrapper

    class FakeListener:
        def __init__(self, device=None):
            # drain() consumes the first batch; the wait loop then sees 'a'.
            self.batches = [[], ["a"]]

        def pop_pressed_keys(self):
            return self.batches.pop(0) if self.batches else []

    monkeypatch.setattr(session_module, "KeyboardListener", FakeListener)

    class Env(gym.Env):
        def __init__(self):
            self.action_space = spaces.Box(-1, 1, shape=(4,), dtype=np.float32)
            self.steps = 0
            self._num_steps = 0
            self._success_hold_counter = 0

        def reset(self, seed=None, options=None):
            return {"pose": 0}, {}

        def get_hold_action(self):
            return np.zeros(self.action_space.shape, dtype=np.float32)

        def step(self, action):
            self.steps += 1
            self._num_steps += 1
            self._success_hold_counter += 1
            return {"pose": self.steps}, 0.0, False, False, {}

    env = KeyboardEvalControlWrapper(gym.Wrapper(Env()))
    obs, _ = env.reset()
    assert env.unwrapped.steps == 1
    assert env.unwrapped._num_steps == 0
    assert env.unwrapped._success_hold_counter == 0
    assert obs["pose"] == 1
    assert env._running is True


def test_eval_control_idle_wait_does_not_step_zeros_without_a_hold(
    monkeypatch,
):
    import numpy as np
    from gymnasium import spaces

    from rlinf.envs.real.wrappers.episode import session as session_module
    from rlinf.envs.real.wrappers.episode.eval_control import KeyboardEvalControlWrapper

    class FakeListener:
        def __init__(self, device=None):
            self.batches = [[], ["a"]]

        def pop_pressed_keys(self):
            return self.batches.pop(0) if self.batches else []

    monkeypatch.setattr(session_module, "KeyboardListener", FakeListener)

    class Env(gym.Env):
        def __init__(self):
            self.action_space = spaces.Box(-1, 1, shape=(4,), dtype=np.float32)
            self.steps = 0

        def reset(self, seed=None, options=None):
            return {"pose": 0}, {}

        def step(self, action):
            self.steps += 1
            return {"pose": self.steps}, 0.0, False, False, {}

    env = KeyboardEvalControlWrapper(Env())
    obs, _ = env.reset()
    assert env.env.steps == 0
    assert obs["pose"] == 0
    assert env._running is True


def test_eval_control_idle_wait_sleeps_when_hold_raises(monkeypatch):
    import numpy as np
    from gymnasium import spaces

    from rlinf.envs.real.wrappers.episode import session as session_module
    from rlinf.envs.real.wrappers.episode.eval_control import KeyboardEvalControlWrapper

    class FakeListener:
        def __init__(self, device=None):
            self.batches = [[], ["a"]]

        def pop_pressed_keys(self):
            return self.batches.pop(0) if self.batches else []

    monkeypatch.setattr(session_module, "KeyboardListener", FakeListener)

    class Env(gym.Env):
        def __init__(self):
            self.action_space = spaces.Box(-1, 1, shape=(4,), dtype=np.float32)
            self.steps = 0

        def reset(self, seed=None, options=None):
            return {"pose": 0}, {}

        def get_hold_action(self):
            raise AttributeError("commands deltas, so it has no pose to hold")

        def step(self, action):
            self.steps += 1
            return {"pose": self.steps}, 0.0, False, False, {}

    env = KeyboardEvalControlWrapper(Env())
    obs, _ = env.reset()
    assert env.env.steps == 0
    assert obs["pose"] == 0
    assert env._running is True


def test_every_keyboard_wrapper_shares_the_session(monkeypatch):
    from rlinf.envs.real.wrappers.episode import (
        KeyboardEvalControlWrapper,
        KeyboardRewardDoneMultiStageWrapper,
        KeyboardRewardDoneWrapper,
        KeyboardRLTPolicySwitchWrapper,
        KeyboardStartEndWrapper,
    )
    from rlinf.envs.real.wrappers.episode.session import KeyboardSession

    for wrapper in (
        KeyboardEvalControlWrapper,
        KeyboardRLTPolicySwitchWrapper,
        KeyboardStartEndWrapper,
        KeyboardRewardDoneWrapper,
        KeyboardRewardDoneMultiStageWrapper,
    ):
        assert issubclass(wrapper, KeyboardSession), wrapper.__name__


def test_keyboard_reward_wrapper_replaces_task_success_with_the_rating(monkeypatch):
    """The operator's rating owns success, so a task's flag cannot overrule it."""
    from gymnasium import spaces

    from rlinf.envs.real.wrappers.episode import session as session_module
    from rlinf.envs.real.wrappers.episode.reward_done import (
        KeyboardRewardDoneWrapper,
    )

    class FakeListener:
        keys = [None, "a", "c"]

        def __init__(self, device=None):
            pass

        def get_key(self):
            return self.keys.pop(0)

        def pop_pressed_keys(self):
            return []

    monkeypatch.setattr(session_module, "KeyboardListener", FakeListener)

    class Env(gym.Env):
        """A dense-reward task that reports reaching its goal on every step."""

        action_space = spaces.Box(-1, 1, shape=(1,), dtype=np.float32)

        def reset(self, seed=None, options=None):
            return {}, {}

        def step(self, action):
            return {}, -0.01, False, False, {"success": True}

    env = KeyboardRewardDoneWrapper(Env())
    env.reset()
    for expected_reward, expected_success in ((0, False), (-1, False), (1, True)):
        _, reward, _, _, info = env.step(np.zeros(1, dtype=np.float32))
        assert reward == expected_reward
        assert info["success"] is expected_success


@pytest.mark.parametrize("wrapper", ["start_end", "eval_control", "pico"])
def test_operator_wrappers_hide_task_success_until_the_operator_rates(
    monkeypatch, wrapper
):
    """A task's own success flag never ends an operator-rated episode as success."""
    from rlinf.envs.real.wrappers.episode import session as session_module
    from rlinf.envs.real.wrappers.episode.eval_control import (
        KeyboardEvalControlWrapper,
    )
    from rlinf.envs.real.wrappers.episode.pico_control import (
        PicoEpisodeControlWrapper,
    )
    from rlinf.envs.real.wrappers.episode.start_end import KeyboardStartEndWrapper

    # Start, one unrated step, then the operator marks success.
    presses = {"pico": [[], ["X"]]}.get(wrapper, [["a"], [], ["c"]])

    class FakeListener:
        def __init__(self, device=None):
            pass

        def pop_pressed_keys(self):
            return presses.pop(0) if presses else []

    monkeypatch.setattr(session_module, "KeyboardListener", FakeListener)

    class Env(gym.Env):
        """A task that reports reaching its goal on every step."""

        config = SimpleNamespace(is_dummy=False)

        def reset(self, seed=None, options=None):
            return {}, {}

        def step(self, action):
            return {}, 1.0, True, False, {"success": True}

    if wrapper == "pico":
        env = PicoEpisodeControlWrapper(Env())
        env._running = True
        monkeypatch.setattr(env, "_drain_presses", lambda: presses.pop(0))
    else:
        cls = {
            "start_end": KeyboardStartEndWrapper,
            "eval_control": KeyboardEvalControlWrapper,
        }[wrapper]
        env = cls(Env())
        env.step(None)  # The start press.

    _, _, terminated, _, info = env.step(None)
    assert info["success"] is False
    assert terminated is False

    _, reward, terminated, _, info = env.step(None)
    assert info["success"] is True
    assert reward == 1.0
    assert terminated is True


def test_episode_wrappers_report_through_the_logger():
    episode_dir = _ROOT / "rlinf" / "envs" / "real" / "episode"
    offenders = sorted(
        path.name
        for path in episode_dir.glob("*.py")
        if re.search(r"^\s*print\(", path.read_text(), re.M)
    )

    assert offenders == []


def test_euler_conversion_is_one_wrapper_for_any_arm_count():
    import numpy as np
    from gymnasium import spaces

    from rlinf.envs.real.wrappers.transforms import (
        DualQuat2EulerWrapper,
        Quat2EulerWrapper,
    )

    class Env(gym.Env):
        def __init__(self, dim):
            self.observation_space = spaces.Dict(
                {
                    "state": spaces.Dict(
                        {"tcp_pose": spaces.Box(-np.inf, np.inf, (dim,))}
                    )
                }
            )

    identity_quat = np.array([0.0, 0.0, 0.0, 1.0])
    one = np.concatenate([np.array([1.0, 2.0, 3.0]), identity_quat])

    single = Quat2EulerWrapper(Env(7))
    dual = DualQuat2EulerWrapper(Env(14))

    assert single.observation_space["state"]["tcp_pose"].shape == (6,)
    assert dual.observation_space["state"]["tcp_pose"].shape == (12,)

    got = single.observation({"state": {"tcp_pose": one.copy()}})["state"]["tcp_pose"]
    assert np.allclose(got, [1.0, 2.0, 3.0, 0.0, 0.0, 0.0])

    both = dual.observation({"state": {"tcp_pose": np.concatenate([one, one])}})
    assert np.allclose(both["state"]["tcp_pose"], [1.0, 2.0, 3.0, 0, 0, 0] * 2)


# Full wrapper stacks built through the production builders


def _dummy_franka(env_cls=None, **overrides):
    from rlinf.envs.real.franka.base import FrankaEnv

    cfg = {
        "is_dummy": True,
        "enable_camera_player": False,
        "step_frequency": 10000.0,
    }
    robot_info = overrides.pop(
        "robot_info", _robot_info(FrankaConfig(node_rank=0, camera_serials=["dummy"]))
    )
    cfg.update(overrides)
    return (env_cls or FrankaEnv)(
        override_cfg=cfg,
        worker_info=None,
        env_idx=0,
        robot_info=robot_info,
    )


def _chain(env):
    """Return wrapper class names from outermost to innermost."""
    names = []
    while hasattr(env, "env"):
        names.append(type(env).__name__)
        env = env.env
    return names


def test_wrapper_stack_converts_the_pose_it_hands_the_policy():
    from rlinf.envs.real.wrappers import build_stack

    env = _dummy_franka()
    raw, _ = env.reset()
    assert raw["state"]["tcp_pose"].shape == (7,)

    wrapped = build_stack(
        env, {"teleop": "none", "no_gripper": False, "use_relative_frame": True}
    )
    observation, _ = wrapped.reset()

    assert _chain(wrapped) == ["Quat2EulerWrapper", "RelativeFrame"]
    assert observation["state"]["tcp_pose"].shape == (6,)
    wrapped.close()


def test_no_teleop_device_leaves_no_intervention_in_the_stack():
    from rlinf.envs.real.wrappers import build_stack

    wrapped = build_stack(
        _dummy_franka(),
        {"teleop": "none", "no_gripper": False, "use_relative_frame": False},
    )

    assert not any("Intervention" in name for name in _chain(wrapped))
    wrapped.close()


def test_no_gripper_narrows_the_action_the_policy_must_produce():
    from rlinf.envs.real.wrappers import build_stack

    env = _dummy_franka()
    assert env.action_space.shape == (7,)

    wrapped = build_stack(
        env,
        {"teleop": "none", "no_gripper": True, "use_relative_frame": False},
    )

    assert "GripperCloseEnv" in _chain(wrapped)
    assert wrapped.action_space.shape == (6,)
    wrapped.close()


def test_the_no_gripper_default_does_not_wrap_a_dexterous_hand():
    from rlinf.envs.real.wrappers import build_stack

    wrapped = build_stack(
        _dummy_franka(
            robot_info=_robot_info(
                FrankaConfig(
                    node_rank=0,
                    camera_serials=["dummy"],
                    end_effector_type="ruiyan_hand",
                )
            ),
            hand_target_state=np.zeros(6),
            hand_reset_state=np.zeros(6),
        ),
        {"teleop": "none", "use_relative_frame": False},
    )

    assert "GripperCloseEnv" not in _chain(wrapped)
    assert wrapped.action_space.shape == (12,)
    wrapped.close()


def test_gim_arm_keeps_the_unwrapped_legacy_action_and_observation_schema():
    from rlinf.envs.real.gim_arm.base import GimArmEnv, GimArmEnvConfig
    from rlinf.envs.real.wrappers import build_stack

    env = GimArmEnv(
        config=GimArmEnvConfig(is_dummy=True),
        worker_info=None,
        robot_info=None,
        env_idx=0,
    )
    wrapped = build_stack(env, {})

    assert wrapped is env
    assert wrapped.action_space.shape == (7,)
    assert wrapped.observation_space["state"]["tcp_pose"].shape == (7,)
    wrapped.close()


def test_dual_franka_keeps_the_legacy_no_gripper_default():
    from rlinf.envs.real.franka.dual_franka_joint import DualFrankaJointEnv
    from rlinf.envs.real.wrappers import build_stack

    env = DualFrankaJointEnv(
        override_cfg={
            "is_dummy": True,
            "enable_camera_player": False,
            "step_frequency": 10000.0,
        },
        worker_info=None,
        env_idx=0,
        robot_info=_robot_info(
            DualFrankaConfig(
                node_rank=0,
                base_camera_serials=["dummy"],
                left_camera_serials=[],
                right_camera_serials=[],
            )
        ),
    )

    with pytest.raises(NotImplementedError, match="no_gripper"):
        build_stack(env, {"teleop": "none"})
    env.close()


def test_a_task_env_runs_with_its_own_config():
    from rlinf.envs.real.franka.base import COMPLIANCE_DEFAULTS
    from rlinf.envs.real.franka.peg_insertion import PegInsertionEnv

    env = _dummy_franka(
        PegInsertionEnv, target_ee_pose=[0.5, 0.0, 0.1, -3.14, 0.0, 0.0]
    )

    assert env.config.task_description == "peg and insertion"
    # Task-specific gains override shared defaults.
    assert set(env.config.compliance_param) == set(COMPLIANCE_DEFAULTS)
    assert env.config.compliance_param["translational_stiffness"] == 2000

    env.reset()
    observation, reward, terminated, truncated, info = env.step(
        env.action_space.sample()
    )

    assert set(observation) == {"state", "frames"}
    assert isinstance(bool(terminated), bool)
    env.close()


def test_every_registered_task_builds_through_its_entry_point():
    import gymnasium as gym

    from rlinf.envs.real import RealWorldEnv  # noqa: F401  (registers the tasks)

    cfg = {
        "teleop": "none",
        "no_gripper": False,
        "use_relative_frame": False,
    }
    built = []
    for env_id in ("FrankaEnv-v1", "PegInsertionEnv-v1", "BottleEnv-v1"):
        env = gym.make(
            env_id,
            override_cfg={
                "is_dummy": True,
                "enable_camera_player": False,
                "step_frequency": 10000.0,
            },
            worker_info=None,
            env_idx=0,
            env_cfg=cfg,
            robot_info=_robot_info(FrankaConfig(node_rank=0, camera_serials=["dummy"])),
        )
        env.reset()
        env.close()
        built.append(env_id)

    assert built == ["FrankaEnv-v1", "PegInsertionEnv-v1", "BottleEnv-v1"]


def test_converted_pose_stays_inside_the_observation_space():
    from rlinf.envs.real.wrappers import build_stack

    wrapped = build_stack(
        _dummy_franka(),
        {"teleop": "none", "no_gripper": False, "use_relative_frame": False},
    )
    observation, _ = wrapped.reset()

    assert (
        observation["state"]["tcp_pose"].dtype
        == wrapped.observation_space["state"]["tcp_pose"].dtype
    )
    assert wrapped.observation_space.contains(observation)
    wrapped.close()


# Multiple teleoperation devices


class _FakeInner:
    """Provide the environment attributes read by teleoperation builders."""

    def __init__(self, **config: Any) -> None:
        self.config = SimpleNamespace(**config)


def test_one_named_device_resolves_to_one_entry():
    assert resolve_teleop_devices({"teleop": "gello"}, supported=SINGLE_ARM) == [
        "gello"
    ]


def test_saying_nothing_resolves_to_no_entries():
    assert resolve_teleop_devices({}, supported=SINGLE_ARM) == []
    assert resolve_teleop_devices({"teleop": "none"}, supported=SINGLE_ARM) == []


def test_a_list_keeps_every_device_it_names():
    assert resolve_teleop_devices(
        {"teleop": ["spacemouse", "glove"]}, supported=("spacemouse", "glove")
    ) == ["spacemouse", "glove"]


def test_an_entry_carries_its_own_options():
    entries = resolve_teleop_devices(
        {"teleop": [{"gello_joint": {"port": "/dev/left", "drives": "left"}}]},
        supported=("gello_joint",),
    )

    assert entries == [{"gello_joint": {"port": "/dev/left", "drives": "left"}}]


def test_one_device_may_appear_twice_on_different_branches():
    entries = resolve_teleop_devices(
        {
            "teleop": [
                {"gello_joint": {"drives": "left"}},
                {"gello_joint": {"drives": "right"}},
            ]
        },
        supported=("gello_joint",),
    )

    assert [entry["gello_joint"]["drives"] for entry in entries] == ["left", "right"]


def test_a_listed_device_the_env_cannot_drive_is_refused():
    with pytest.raises(ValueError, match="Unsupported teleop device"):
        resolve_teleop_devices(
            {"teleop": ["spacemouse", "glove"]}, supported=("gello_joint", "pico")
        )


def test_a_list_supersedes_a_retired_key_underneath_it():
    with pytest.warns(DeprecationWarning, match="supersedes"):
        entries = resolve_teleop_devices(
            {"teleop": ["spacemouse"], "teleop_device": "none"},
            supported=SINGLE_ARM,
        )

    assert entries == ["spacemouse"]


def test_a_list_supersedes_a_retired_boolean():
    with pytest.warns(DeprecationWarning, match="supersedes"):
        entries = resolve_teleop_devices(
            {"teleop": ["spacemouse"], "use_pico": True}, supported=SINGLE_ARM
        )

    assert entries == ["spacemouse"]


def test_an_empty_list_is_refused():
    with pytest.raises(ValueError, match="'teleop' is empty"):
        resolve_teleop_devices({"teleop": []}, supported=SINGLE_ARM)


def test_none_cannot_share_the_list():
    with pytest.raises(ValueError, match="cannot share the list"):
        resolve_teleop_devices({"teleop": ["none", "spacemouse"]}, supported=SINGLE_ARM)


def test_none_alone_in_a_list_means_nobody_takes_over():
    assert resolve_teleop_devices({"teleop": ["none"]}, supported=SINGLE_ARM) == []


def test_a_two_key_entry_is_refused():
    with pytest.raises(ValueError, match="mapping of one name"):
        resolve_teleop_devices(
            {"teleop": [{"spacemouse": {}, "glove": {}}]},
            supported=("spacemouse", "glove"),
        )


def test_no_device_is_named_in_the_wrapper_stack():
    import inspect

    from rlinf.envs.real import wrappers

    source = inspect.getsource(wrappers)
    for device in ("spacemouse", "glove", "gello_joint", "pico"):
        assert device not in source, f"the wrapper stack still names {device!r}"


def test_a_leader_arm_reads_the_joint_convention_from_the_env():
    from rlinf.envs.real.wrappers.teleop.builder import EnvFacts
    from rlinf.robotics.actions import ActionKind
    from rlinf.robotics.parts.teleop import TeleopDevice

    facts = EnvFacts(
        layout={"left.arm": slice(0, 7), "left.end_effector": slice(7, 8)},
        kinds={
            "left.arm": ActionKind.JOINT_DELTA,
            "left.end_effector": ActionKind.GRIPPER,
        },
        joint_action_scale=0.25,
    )
    entry = TeleopDevice.named("gello_joint").from_config(
        {"left_gello_port": "/dev/left"}, {"drives": "left"}, facts
    )

    assert entry.device.use_delta is True
    assert entry.device.action_scale == 0.25


def test_an_entry_option_wins_over_the_env_default():
    from rlinf.envs.real.wrappers.teleop.builder import EnvFacts
    from rlinf.robotics.actions import ActionKind
    from rlinf.robotics.parts.teleop import TeleopDevice

    facts = EnvFacts(
        layout={"left.arm": slice(0, 7), "left.end_effector": slice(7, 8)},
        kinds={
            "left.arm": ActionKind.JOINT_DELTA,
            "left.end_effector": ActionKind.GRIPPER,
        },
        joint_action_scale=0.25,
    )
    entry = TeleopDevice.named("gello_joint").from_config(
        {"left_gello_port": "/dev/left"},
        {"drives": "left", "action_scale": 0.5},
        facts,
    )

    assert entry.device.action_scale == 0.5
    assert entry.device.use_delta is True


def test_a_failed_teleop_connect_leaves_no_device_open():
    from rlinf.robotics.actions import ActionKind
    from rlinf.robotics.parts.teleop import TeleopEntry, TeleopGroup, TeleopPart

    log: list[str] = []

    class Device(TeleopPart):
        def __init__(self, tag, fail=False):
            self.tag, self.fail = tag, fail

        def _open(self):
            if self.fail:
                raise RuntimeError("cable unplugged")
            log.append(f"open:{self.tag}")
            return self.tag

        def _release(self, device):
            log.append(f"close:{self.tag}")

        PRODUCES = {
            "arm": ActionKind.CARTESIAN_DELTA,
            "end_effector": ActionKind.GRIPPER,
        }

        @property
        def observation_features(self):
            return {}

        def get_observation(self):
            return {}

        def action(self, reading, context):
            from rlinf.robotics.parts.teleop import TeleopAction

            return TeleopAction()

    kinds = {
        f"{side}.{part}": kind
        for side in ("left", "right")
        for part, kind in (
            ("arm", ActionKind.CARTESIAN_DELTA),
            ("end_effector", ActionKind.GRIPPER),
        )
    }
    group = TeleopGroup(
        [
            TeleopEntry(Device("first"), drives="left"),
            TeleopEntry(Device("second", fail=True), drives="right"),
        ],
        available=kinds,
    )

    with pytest.raises(RuntimeError, match="cable unplugged"):
        group.connect()

    assert log == ["open:first", "close:first"], (
        f"the device opened before the failure was left open: {log}"
    )


def test_the_glove_reads_the_key_the_shipped_configs_set():
    from rlinf.robotics.parts.teleop import TeleopDevice

    glove = TeleopDevice.named("glove")
    cfg = {
        "glove_config": {
            "left_port": "/dev/ttyACM7",
            "right_port": "/dev/ttyACM8",
            "frequency": 90,
            "config_file": "/etc/glove.json",
        }
    }

    device = glove.from_config(cfg, {}, None).device
    assert device._left_port == "/dev/ttyACM7"
    assert device._right_port == "/dev/ttyACM8"
    assert device._frequency == 90
    assert device._config_file == "/etc/glove.json"

    # Per-entry options override shared device configuration.
    overridden = glove.from_config(cfg, {"left_port": "/dev/override"}, None).device
    assert overridden._left_port == "/dev/override"

    # The documented default applies when the option is omitted.
    assert glove.from_config({}, {}, None).device._left_port == "/dev/ttyACM0"


def test_every_shipped_teleop_config_key_is_one_a_device_reads():
    import pathlib
    import re

    from rlinf.robotics.parts.teleop import TeleopDevice

    # Every device reads its own config, so scan the whole devices package.
    source = "".join(
        path.read_text()
        for path in pathlib.Path("rlinf/robotics/parts/teleop").glob("*.py")
    )
    read = set(re.findall(r'cfg\.get\(\s*f?"([a-z_{}]+)"', source))
    # A key built per side, like "{drives}_gello_port", covers both sides.
    read |= {
        f"{side}_{key.split('}_', 1)[1]}"
        for key in read
        if key.startswith("{")
        for side in ("left", "right")
    }

    configured: set[str] = set()
    for path in pathlib.Path("examples/embodiment/config").glob("*.yaml"):
        text = path.read_text()
        if "teleop:" not in text:
            continue
        configured |= {
            key
            for key in re.findall(r"^\s{4}([a-z_]+):", text, re.MULTILINE)
            if key.split("_")[0] in TeleopDevice.names()
        }

    unread = sorted(configured - read)
    assert not unread, f"configs set {unread}, which no teleop device reads"


def test_a_teleop_device_is_one_class_that_registers_itself():
    from rlinf.robotics.parts.teleop import TeleopDevice

    # The shipped devices are all registered. Asserting a superset rather than
    # an exact list keeps adding one from editing this test.
    assert set(TeleopDevice.names()) >= {
        "gello",
        "gello_joint",
        "glove",
        "pico",
        "so101_leader",
        "spacemouse",
    }

    # One class answers all three questions: hardware, mapping, and config.
    for name in TeleopDevice.names():
        device_cls = TeleopDevice.named(name)
        assert issubclass(device_cls, TeleopDevice)
        assert callable(device_cls._open)
        assert callable(device_cls.get_observation)
        assert callable(device_cls.action)
        assert callable(device_cls.from_config)
        assert callable(device_cls.streamer)
        assert device_cls.PRODUCES, f"{name} fills no action part"

    # Only a device that bypasses step overrides the streamer hook.
    quiet = [
        name
        for name in TeleopDevice.names()
        if "streamer" not in vars(TeleopDevice.named(name))
    ]
    assert "gello_joint" not in quiet, "the one device that streams must say so"
    assert set(quiet) >= {"gello", "glove", "pico", "so101_leader", "spacemouse"}

    with pytest.raises(ValueError, match="Unknown teleop device"):
        TeleopDevice.named("no_such_device")

    # Duplicate names fail deterministically instead of depending on import order.
    with pytest.raises(ValueError, match="already registered"):

        @TeleopDevice.register("pico")
        class Second(TeleopDevice):
            @classmethod
            def entry(cls, cfg, options, facts):
                raise AssertionError("never built")


def test_every_env_only_offers_teleop_devices_that_exist():
    from rlinf.envs.real.dosw1.base import DOSW1Env
    from rlinf.envs.real.franka.base import FrankaEnv
    from rlinf.envs.real.franka.dual_base import DualFrankaEnv
    from rlinf.envs.real.xsquare.base import Turtle2Env
    from rlinf.robotics.parts.teleop import TeleopDevice

    known = set(TeleopDevice.names())
    for env_cls in (FrankaEnv, DualFrankaEnv, Turtle2Env, DOSW1Env):
        offered = set(getattr(env_cls, "TELEOP", ()))
        unknown = sorted(offered - known)
        assert not unknown, f"{env_cls.__name__} offers {unknown}, which do not exist"


def test_the_streamer_comes_from_the_registry_not_the_stack():
    from rlinf.envs.real.wrappers.teleop.builder import EnvFacts
    from rlinf.robotics.parts.teleop import TeleopDevice

    quiet = EnvFacts(layout={}, kinds={}, direct_stream=False)
    assert TeleopDevice.named("gello_joint").streamer({}, quiet, []) is None


# Environment action declarations


def _declared(cls, **attrs):
    """Return the action parts declared by an environment class."""
    return cls.action_parts(SimpleNamespace(**attrs))


def test_every_env_declares_parts_that_tile_its_action():
    from rlinf.envs.real.dosw1.base import DOSW1Env
    from rlinf.envs.real.franka.base import FrankaEnv
    from rlinf.envs.real.gim_arm.base import GimArmEnv
    from rlinf.envs.real.xsquare.base import Turtle2Env

    cases = [
        (7, _declared(FrankaEnv, _is_hand=False)),
        (
            12,
            _declared(
                FrankaEnv, _is_hand=True, _ee_interface=SimpleNamespace(action_dim=6)
            ),
        ),
        (7, _declared(GimArmEnv)),
        (7, _declared(Turtle2Env, config=SimpleNamespace(use_arm_ids=[1]))),
        (14, _declared(Turtle2Env, config=SimpleNamespace(use_arm_ids=[0, 1]))),
        (14, _declared(DOSW1Env)),
    ]
    for width, parts in cases:
        assert sum(part.width for part in parts) == width


def test_a_two_armed_robot_names_both_arms():
    from rlinf.envs.real.xsquare.base import Turtle2Env

    parts = _declared(Turtle2Env, config=SimpleNamespace(use_arm_ids=[0, 1]))

    assert [part.name for part in parts] == [
        "left.arm",
        "left.end_effector",
        "right.arm",
        "right.end_effector",
    ]


def test_two_arms_of_the_same_width_can_mean_different_things():
    from rlinf.envs.real.franka.base import FrankaEnv
    from rlinf.envs.real.gim_arm.base import GimArmEnv
    from rlinf.robotics.actions import ActionKind

    franka_arm = _declared(FrankaEnv, _is_hand=False)[0]
    gim_arm = _declared(GimArmEnv)[0]

    assert franka_arm.width == gim_arm.width == 6
    assert franka_arm.kind is ActionKind.CARTESIAN_DELTA
    assert gim_arm.kind is ActionKind.JOINT_POSITION


def test_an_env_that_declares_nothing_cannot_be_teleoperated():
    from rlinf.envs.real.wrappers.teleop.layout import action_spec

    class Bare:
        unwrapped = None

        def get_wrapper_attr(self, name):
            raise AttributeError(name)

    Bare.unwrapped = Bare()
    with pytest.raises(AttributeError, match="does not declare action_parts"):
        action_spec(Bare())


def test_a_declaration_that_does_not_tile_the_action_is_refused():
    import gymnasium as gym

    from rlinf.envs.real.wrappers.teleop.layout import action_spec
    from rlinf.robotics.actions import ActionKind, ActionPart

    class Wrong:
        action_space = gym.spaces.Box(-1, 1, (7,), np.float32)

        def action_parts(self):
            return (ActionPart("arm", 6, ActionKind.CARTESIAN_DELTA),)

        def get_wrapper_attr(self, name):
            return getattr(self, name)

    env = Wrong()
    env.unwrapped = env
    with pytest.raises(ValueError, match="declares parts covering 6"):
        action_spec(env)


def test_a_device_that_means_something_else_is_refused():
    from rlinf.robotics.actions import ActionKind
    from rlinf.robotics.parts.teleop import SpaceMouse, TeleopEntry, TeleopGroup

    joint_arm = {
        "arm": ActionKind.JOINT_POSITION,
        "end_effector": ActionKind.GRIPPER,
    }
    # A SpaceMouse drives Cartesian deltas, so it cannot fill a joint arm.
    with pytest.raises(ValueError, match="mean different things"):
        TeleopGroup([TeleopEntry(SpaceMouse())], available=joint_arm)


# Teleoperation compatibility of shipped configurations


def _task_classes():
    """Return registered real-world task classes keyed by Gym ID.

    The robot packages are read from the list the env package itself loads,
    so a newly added robot is covered here without editing this helper.
    """
    import importlib

    import rlinf.envs.real as real

    classes = {}
    for name in real._ROBOT_PACKAGES:
        module = importlib.import_module(name, real.__name__)
        classes.update(getattr(module, "TASKS", {}))
    return classes


def _env_configs():
    """Return each shipped environment config and its Gym ID.

    A run config layers an ``env/<name>`` file into ``env.train`` or
    ``env.eval`` and may override the device there, so both halves are read.
    """
    import yaml

    roots = [_ROOT / "examples", _ROOT / "evaluations"]
    env_files = {}
    for root in roots:
        for path in root.rglob("env/*.yaml"):
            try:
                doc = yaml.safe_load(path.read_text()) or {}
            except yaml.YAMLError:
                continue
            env_id = (doc.get("init_params") or {}).get("id")
            # Simulated environments have no real-world teleoperation contract.
            if env_id and str(doc.get("env_type", "")) in ("real", "realworld"):
                env_files[path.stem] = (path, doc, str(env_id))

    for path, doc, env_id in env_files.values():
        yield path, doc, env_id

    pattern = re.compile(r"env/([\w-]+)@env\.(train|eval)")
    for root in roots:
        for path in root.rglob("*.yaml"):
            if path.parent.name == "env":
                continue
            try:
                doc = yaml.safe_load(path.read_text()) or {}
            except yaml.YAMLError:
                continue
            for entry in doc.get("defaults") or []:
                match = pattern.search(str(entry))
                if not match:
                    continue
                base = env_files.get(match.group(1))
                if base is None:
                    continue
                section = ((doc.get("env") or {}).get(match.group(2))) or {}
                if any(key in section for key in ("teleop", "teleop_device")):
                    yield path, section, base[2]


def test_shipped_configs_name_devices_their_env_can_drive():
    classes = _task_classes()
    offenders = []
    for path, section, env_id in _env_configs():
        env_cls = classes.get(env_id)
        if env_cls is None:
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                resolve_teleop_devices(
                    section,
                    supported=getattr(env_cls, "TELEOP", ()),
                    default=getattr(env_cls, "TELEOP_DEFAULT", NO_DEVICE),
                )
        except ValueError as error:
            offenders.append(f"{path.relative_to(_ROOT)} ({env_id}): {error}")

    assert offenders == []


def test_every_shipped_config_names_a_registered_task():
    classes = _task_classes()
    unknown = sorted(
        {
            env_id
            for _, _, env_id in _env_configs()
            if env_id not in classes and env_id.endswith("-v1")
        }
    )

    assert unknown == []


def test_real_env_is_registered_as_physical_and_retired_alias_rejected():
    from rlinf.envs import EnvRegistry

    manifest = EnvRegistry.get("real")
    assert manifest.name == "real"
    assert manifest.physical is True
    with pytest.raises(KeyError):
        EnvRegistry.get("realworld")


def test_no_worker_compares_the_env_type_to_a_bare_string():
    offenders = []
    for path in (_ROOT / "rlinf" / "workers").rglob("*.py"):
        for number, line in enumerate(path.read_text().splitlines(), 1):
            if re.search(r'env_type\s*[!=]=\s*["\']', line):
                offenders.append(f"{path.relative_to(_ROOT)}:{number}")

    assert offenders == []


def _resolved(doc, value):
    """Resolve a ``${a.b.c}`` interpolation within one document."""
    if not isinstance(value, str) or not value.startswith("${"):
        return value
    node = doc
    for key in value[2:-1].split("."):
        if not isinstance(node, dict) or key not in node:
            return None
        node = node[key]
    return _resolved(doc, node)


def _merged_sections(path, doc):
    """Yield each environment section after Hydra-style composition.

    A section layers its own keys over the ``env/<name>`` file its ``defaults``
    names, and ``override_cfg`` merges key by key rather than wholesale. What
    the section leaves out it inherits, which is how a task ends up on a
    different robot than the one it trained on.
    """
    import yaml

    pattern = re.compile(r"env/([\w-]+)@env\.(train|eval)")
    for entry in doc.get("defaults") or []:
        match = pattern.search(str(entry))
        if not match:
            continue
        base_path = path.parent / "env" / f"{match.group(1)}.yaml"
        if not base_path.exists():
            continue
        try:
            base = yaml.safe_load(base_path.read_text()) or {}
        except yaml.YAMLError:
            continue
        section = ((doc.get("env") or {}).get(match.group(2))) or {}
        merged = {**base, **section}
        merged["override_cfg"] = {
            **(base.get("override_cfg") or {}),
            **(section.get("override_cfg") or {}),
        }
        yield match.group(2), merged, str((base.get("init_params") or {}).get("id"))


def test_shipped_configs_give_the_policy_the_action_width_it_expects():
    import yaml

    from rlinf.envs.real.franka.base import FrankaEnv

    classes = _task_classes()
    offenders = []
    for path in (_ROOT / "examples").rglob("*.yaml"):
        if path.parent.name == "env":
            continue
        try:
            doc = yaml.safe_load(path.read_text()) or {}
        except yaml.YAMLError:
            continue
        if not isinstance(doc, dict):
            continue
        # A model section may itself be an interpolation, e.g. ${actor.model}.
        model = _resolved(doc, (doc.get("rollout") or {}).get("model"))
        if not isinstance(model, dict):
            continue
        action_dim = _resolved(doc, model.get("action_dim"))
        if not isinstance(action_dim, int):
            continue
        for name, section, env_id in _merged_sections(path, doc):
            # This legacy action layout applies only to single-arm Franka.
            env_cls = classes.get(env_id)
            if env_cls is None or not issubclass(env_cls, FrankaEnv):
                continue
            hardware_configs = [
                config
                for group in doc.get("cluster", {}).get("node_groups", [])
                if group.get("hardware", {}).get("type") == "Franka"
                for config in group["hardware"].get("configs", [])
            ]
            end_effector = str(
                hardware_configs[0].get("end_effector_type", "franka_gripper")
                if hardware_configs
                else "franka_gripper"
            )
            from rlinf.robotics.robots.franka import FrankaRobot

            hardware = hardware_configs[0] if hardware_configs else {}
            driver = FrankaRobot.end_effector_class(
                backend=hardware.get("backend"),
                gripper_type=hardware.get("gripper_type"),
                end_effector_type=hardware.get("end_effector_type"),
            )
            parts = FrankaEnv.action_parts(
                SimpleNamespace(_is_hand=driver.is_hand, _ee_interface=driver)
            )
            width = sum(part.width for part in parts)
            if width != action_dim:
                offenders.append(
                    f"{path.relative_to(_ROOT)} env.{name}: {end_effector} gives "
                    f"{width}, model wants {action_dim}"
                )

    assert offenders == []


def test_direct_stream_gello_opens_one_reader_per_port(monkeypatch):
    """The streamer reuses the group's devices instead of reopening ports."""
    import numpy as np

    from rlinf.envs.real.wrappers.teleop import builder as builder_module
    from rlinf.robotics.parts.teleop import (
        GelloJoint,
        TeleopDevice,
        TeleopEntry,
        gello_joint,
    )

    opened = []

    class FakeExpert:
        def __init__(self, port):
            opened.append(port)
            self.ready = True

        def get_action(self):
            return np.zeros(7), np.zeros(1)

        def close(self):
            pass

    # The reader lives in the device module now, so the class is what a test
    # replaces rather than a separate module.
    monkeypatch.setattr(gello_joint, "GelloJointExpert", FakeExpert)

    arms = {side: GelloJoint(port=f"/dev/{side}") for side in ("left", "right")}
    entries = [TeleopEntry(arm, drives=side) for side, arm in arms.items()]
    try:
        for arm in arms.values():
            arm.connect()
        assert opened == ["/dev/left", "/dev/right"]

        facts = builder_module.EnvFacts(layout={}, kinds={}, direct_stream=True)
        streamer = TeleopDevice.named("gello_joint").streamer({}, facts, entries)

        assert opened == ["/dev/left", "/dev/right"], (
            f"the streamer opened more readers: {opened}"
        )
        assert streamer.left_arm is arms["left"]
        assert streamer.right_arm is arms["right"]
    finally:
        for arm in arms.values():
            arm.disconnect()


def _tianji_env(**overrides):
    """Build a Tianji reach env against the faked ROS 2 driver."""
    from rlinf.envs.real.tianji import TianjiReachEnv

    settings = {
        # Slower than the fake driver's 20 Hz joint feed, so each observation
        # carries the pose the step commanded.
        "step_frequency": 10.0,
        "enable_camera_player": False,
        "reset_duration": 0.02,
    }
    settings.update(overrides)
    return TianjiReachEnv(
        settings,
        env_idx=0,
        robot_info=_robot_info(TianjiConfig(node_rank=0, robot_ip="192.168.1.190")),
    )


@pytest.mark.placement
def test_tianji_env_splits_its_action_between_the_two_arms():
    """The first seven action entries drive the left arm, the rest the right."""
    from robot_mocks import mocked_sdks

    with mocked_sdks():
        env = _tianji_env()
        try:
            assert env.action_space.shape == (14,)
            assert [(part.name, part.width) for part in env.action_parts()] == [
                ("left.arm", 7),
                ("right.arm", 7),
            ]
            observation, _ = env.reset()
            assert set(observation["state"]) == {"arm_joint_position"}
            np.testing.assert_allclose(
                observation["state"]["arm_joint_position"], np.zeros(14), atol=1e-6
            )

            action = np.zeros(14, dtype=np.float32)
            action[0] = 0.2  # left Joint1
            action[7] = 0.3  # right Joint1
            observation, *_ = env.step(action)
            np.testing.assert_allclose(
                observation["state"]["arm_joint_position"], action, atol=1e-6
            )
        finally:
            env.close()


@pytest.mark.placement
@pytest.mark.parametrize("command", ["step", "reset"])
def test_tianji_env_stops_both_arms_when_one_arm_fails(monkeypatch, command):
    """A command that fails on one arm also cancels the other arm's goal."""
    from robot_mocks import mocked_sdks

    from rlinf.robotics.robots import TianjiRobot

    build = TianjiRobot.build.__func__

    def build_in_process(cls, *args, **kwargs):
        # In-process arms talk to this process's fake controller.
        return build(cls, *args, **{**kwargs, "node_rank": None})

    monkeypatch.setattr(TianjiRobot, "build", classmethod(build_in_process))
    with mocked_sdks():
        import rclpy

        env = _tianji_env()
        try:
            env.reset()
            rclpy.tianji_behavior.update(
                finish=False,
                reject_on=("/left_arm_controller/follow_joint_trajectory",),
            )
            action = np.zeros(14, dtype=np.float32)
            start = time.monotonic()
            with pytest.raises(RuntimeError, match="left goal .* rejected"):
                if command == "step":
                    # The rejection reaches the caller on the next command.
                    env.step(action)
                    env.step(action)
                else:
                    env.reset()
            assert len(rclpy.tianji_canceled) == 1
            # Canceled at once, not when the right arm's own reset times out.
            assert time.monotonic() - start < env._arms["right"].RESULT_TIMEOUT_MARGIN

            # Both arms take new goals once the fault is cleared.
            rclpy.tianji_behavior.update(finish=True, reject_on=())
            env.reset()
            env.step(action)
        finally:
            env.close()


def test_tianji_env_stops_both_arms_when_a_reset_is_interrupted(monkeypatch):
    """Ctrl-C while both arms reset cancels both goals before it propagates."""
    import concurrent.futures

    from robot_mocks import mocked_sdks

    from rlinf.robotics.robots import TianjiRobot

    build = TianjiRobot.build.__func__

    def build_in_process(cls, *args, **kwargs):
        # In-process arms talk to this process's fake controller.
        return build(cls, *args, **{**kwargs, "node_rank": None})

    monkeypatch.setattr(TianjiRobot, "build", classmethod(build_in_process))
    with mocked_sdks():
        import rclpy

        env = _tianji_env()
        try:
            env.reset()
            rclpy.tianji_behavior["finish"] = False
            wait = concurrent.futures.wait
            calls: list[int] = []

            def interrupt_once(*args, **kwargs):
                calls.append(1)
                if len(calls) == 1:
                    time.sleep(0.3)  # Both reset goals are running by now.
                    raise KeyboardInterrupt
                return wait(*args, **kwargs)

            monkeypatch.setattr(concurrent.futures, "wait", interrupt_once)
            start = time.monotonic()
            with pytest.raises(KeyboardInterrupt):
                env.reset()
            monkeypatch.setattr(concurrent.futures, "wait", wait)
            assert len({id(goal) for goal in rclpy.tianji_canceled}) == 2
            # Canceled at once, not when each arm's own reset times out.
            assert time.monotonic() - start < env._arms["left"].RESULT_TIMEOUT_MARGIN
        finally:
            env.close()


def test_tianji_env_stops_both_arms_when_a_step_cannot_observe(monkeypatch):
    """Goals a failed step sent are canceled, since the caller never sees it."""
    from robot_mocks import mocked_sdks

    from rlinf.robotics.robots import TianjiRobot

    build = TianjiRobot.build.__func__

    def build_in_process(cls, *args, **kwargs):
        # In-process arms talk to this process's fake controller.
        return build(cls, *args, **{**kwargs, "node_rank": None})

    monkeypatch.setattr(TianjiRobot, "build", classmethod(build_in_process))
    with mocked_sdks():
        import rclpy

        env = _tianji_env()
        try:
            env.reset()
            rclpy.tianji_behavior["finish"] = False

            def lose_the_cameras():
                raise RuntimeError("camera lost")

            monkeypatch.setattr(env, "_get_observation", lose_the_cameras)
            with pytest.raises(RuntimeError, match="camera lost"):
                env.step(np.zeros(14, dtype=np.float32))
            assert len(rclpy.tianji_canceled) == 2
        finally:
            env.close()


@pytest.mark.placement
def test_tianji_reach_terminates_on_success_with_dense_reward():
    """Success ends the episode whatever the reward shaping, and is reported."""
    from robot_mocks import mocked_sdks

    target = np.linspace(-0.3, 0.3, 14)
    with mocked_sdks():
        env = _tianji_env(target_joint_qpos=target.tolist(), use_dense_reward=True)
        try:
            env.reset()
            _, reward, terminated, _, info = env.step(np.zeros(14, dtype=np.float32))
            assert reward < 0 and not terminated and not info["success"]

            _, reward, terminated, _, info = env.step(target.astype(np.float32))
            assert reward == pytest.approx(0.0, abs=1e-5)
            assert terminated and info["success"]
        finally:
            env.close()


@pytest.mark.placement
def test_tianji_reach_counts_an_exact_hit_at_zero_tolerance():
    """A zero threshold still accepts the target itself."""
    from robot_mocks import mocked_sdks

    # Exact in float32, so the commanded pose is the target itself.
    target = np.full(14, 0.25)
    with mocked_sdks():
        env = _tianji_env(target_joint_qpos=target.tolist(), reward_threshold=0.0)
        try:
            env.reset()
            _, reward, terminated, _, info = env.step(target.astype(np.float32))
            assert reward == 1.0
            assert terminated and info["success"]
        finally:
            env.close()


@pytest.mark.placement
def test_tianji_env_reports_camera_frames_in_rgb():
    """Camera backends deliver BGR; the env hands the policy RGB."""
    from robot_mocks import mocked_sdks

    from rlinf.envs.real.tianji import TianjiReachEnv

    config = TianjiConfig(
        node_rank=0,
        robot_ip="192.168.1.190",
        head_camera_serials=["MOCK0002"],
        head_camera_type="orbbec",
    )
    with mocked_sdks():
        env = TianjiReachEnv(
            {"step_frequency": 10.0, "enable_camera_player": False},
            env_idx=0,
            robot_info=_robot_info(config),
        )
        try:
            shown: list[dict[str, np.ndarray]] = []
            env.camera_player.put_frame = shown.append
            observation, _ = env.reset()
            # The fake Orbbec paints every pixel BGR (32, 96, 192).
            np.testing.assert_array_equal(
                observation["frames"]["head_1"][10, 10], [192, 96, 32]
            )
            # The OpenCV preview keeps the camera's BGR order.
            np.testing.assert_array_equal(shown[-1]["head_1"][10, 10], [32, 96, 192])
        finally:
            env.close()


@pytest.mark.placement
def test_tianji_dense_reward_success_reaches_the_rollout_metrics(tmp_path):
    """A shaped reward never reaches 1.0, so success comes from the task's flag."""
    from omegaconf import OmegaConf
    from robot_mocks import mocked_sdks

    from rlinf.envs.real import RealWorldEnv

    target = np.linspace(-0.3, 0.3, 14)
    cfg = OmegaConf.load(_ROOT / "examples/embodiment/config/env/tianji_reach.yaml")
    cfg.video_cfg.video_base_dir = str(tmp_path)
    cfg.override_cfg = {
        "step_frequency": 10.0,
        "enable_camera_player": False,
        "reset_duration": 0.02,
        "use_dense_reward": True,
        "target_joint_qpos": target.tolist(),
    }
    config = TianjiConfig(
        node_rank=0, robot_ip="192.168.1.190", head_camera_serials=["MOCK0001"]
    )
    with mocked_sdks():
        env = RealWorldEnv(
            cfg,
            num_envs=1,
            seed_offset=0,
            total_num_processes=1,
            worker_info=SimpleNamespace(
                hardware_infos=[_robot_info(config)], cluster_node_rank=0, rank=0
            ),
        )
        try:
            env.reset()
            _, reward, *_, infos = env.step(target[None].astype(np.float32))
            assert float(reward[0]) == pytest.approx(0.0, abs=1e-5)
            assert bool(infos["episode"]["success_once"][0])
        finally:
            env.close()


@pytest.mark.placement
def test_reported_failure_overrides_a_full_reward(tmp_path, monkeypatch):
    """A wrapper's success=False wins even when the task's reward reaches 1.0."""
    from omegaconf import OmegaConf
    from robot_mocks import mocked_sdks

    from rlinf.envs.real import RealWorldEnv
    from rlinf.envs.real.wrappers.episode import session as session_module

    class SilentListener:
        def __init__(self, device=None):
            pass

        def pop_pressed_keys(self):
            return []

    monkeypatch.setattr(session_module, "KeyboardListener", SilentListener)
    target = np.linspace(-0.3, 0.3, 14)
    cfg = OmegaConf.load(_ROOT / "examples/embodiment/config/env/tianji_reach.yaml")
    cfg.video_cfg.video_base_dir = str(tmp_path)
    # The operator owns success, and has not rated this episode yet.
    cfg.keyboard_reward_wrapper = "start_end"
    cfg.override_cfg = {
        "step_frequency": 10.0,
        "enable_camera_player": False,
        "reset_duration": 0.02,
        "target_joint_qpos": target.tolist(),
    }
    config = TianjiConfig(
        node_rank=0, robot_ip="192.168.1.190", head_camera_serials=["MOCK0001"]
    )
    with mocked_sdks():
        env = RealWorldEnv(
            cfg,
            num_envs=1,
            seed_offset=0,
            total_num_processes=1,
            worker_info=SimpleNamespace(
                hardware_infos=[_robot_info(config)], cluster_node_rank=0, rank=0
            ),
        )
        try:
            env.reset()
            _, reward, *_, infos = env.step(target[None].astype(np.float32))
            assert float(reward[0]) == 1.0
            assert not bool(infos["episode"]["success_once"][0])
        finally:
            env.close()


def test_tianji_reach_config_keeps_the_task_horizon():
    """The env's episode limit replaces the task's, so the two must agree."""
    from omegaconf import OmegaConf

    from rlinf.envs.real.tianji import TianjiReachConfig

    cfg = OmegaConf.load(_ROOT / "examples/embodiment/config/env/tianji_reach.yaml")
    task = TianjiReachConfig(**OmegaConf.to_container(cfg.override_cfg))
    assert cfg.max_episode_steps == task.max_num_steps


def test_tianji_env_validates_actions_and_config():
    """Malformed actions and out-of-bounds poses fail loudly."""
    from rlinf.envs.real.tianji import TianjiReachConfig, TianjiReachEnv

    env = TianjiReachEnv({"is_dummy": True, "step_frequency": 10000.0})
    with pytest.raises(ValueError, match="shape"):
        env.step(np.zeros(7))
    with pytest.raises(ValueError, match="finite"):
        env.step(np.full(14, np.inf))
    env.close()

    with pytest.raises(ValueError, match="target_joint_qpos"):
        TianjiReachConfig(target_joint_qpos=[5.0] * 14)
    with pytest.raises(ValueError, match="URDF"):
        TianjiReachConfig(joint_limit_low=[-4.0] * 14)
    with pytest.raises(ValueError, match="reset_joint_qpos"):
        TianjiReachConfig(reset_joint_qpos=[float("nan")] * 14)
    with pytest.raises(ValueError, match="must not exceed"):
        TianjiReachConfig(joint_limit_low=[0.5] * 14, joint_limit_high=[0.4] * 14)


def test_tianji_env_names_head_and_wrist_frames():
    """Head (mast) cameras report as head_N; wrist cameras as {side}_wrist_N."""
    from rlinf.envs.real.tianji import TianjiReachEnv

    config = TianjiConfig(
        node_rank=0,
        disable_validate=True,
        left_camera_serials=["L1"],
        head_camera_serials=["H1", "H2"],
    )
    env = TianjiReachEnv({"is_dummy": True}, robot_info=_robot_info(config))
    assert set(env.observation_space["frames"].spaces) == {
        "left_wrist_1",
        "head_1",
        "head_2",
    }
    env.close()


def _so101_env(robot_info=None, **overrides):
    """Build an SO-101 reach env against the faked lerobot SDK."""
    from rlinf.envs.real.so101 import SO101ReachEnv

    settings = {
        "target_joint_qpos": [0.0] * 5,
        # Do not pace the test at the real 10 Hz control rate.
        "step_frequency": 1000.0,
        # Headless: there is no display to show frames on.
        "enable_camera_player": False,
        "reset_duration": 0.02,
        "reset_joint_speed": 10.0,
    }
    settings.update(overrides)
    return SO101ReachEnv(
        settings,
        env_idx=0,
        robot_info=robot_info
        or _robot_info(
            SO101Config(
                node_rank=0, serial_port="/dev/mock-so101", calibration_id="bench"
            )
        ),
    )


@pytest.mark.placement
def test_so101_env_runs_a_whole_episode_against_a_faked_arm():
    from robot_mocks import mocked_sdks

    with mocked_sdks():
        env = _so101_env(max_num_steps=3)
        try:
            observation, _ = env.reset()
            assert set(observation["state"]) == {
                "arm_joint_position",
                "gripper_position",
            }
            assert observation["state"]["arm_joint_position"].shape == (5,)

            # Five joints plus one gripper opening, which is 0..1 not -1..1.
            assert env.action_space.shape == (6,)
            assert env.action_space.low[5] == pytest.approx(0.0)
            assert env.action_space.high[5] == pytest.approx(1.0)
            assert [(part.name, part.width) for part in env.action_parts()] == [
                ("arm", 5),
                ("end_effector", 1),
            ]

            for _ in range(3):
                _, _, _, truncated, _ = env.step(np.zeros(6, dtype=np.float32))
            assert truncated, "the episode should truncate at max_num_steps"
        finally:
            env.close()


def test_so101_task_description_comes_from_task_config():
    from robot_mocks import mocked_sdks

    with mocked_sdks():
        env = _so101_env(task_description="pick up an object")
        try:
            assert env.task_description == "pick up an object"
        finally:
            env.close()


@pytest.mark.placement
def test_so101_env_keeps_its_action_in_radians_across_a_degree_driver():
    """The env speaks radians; only the driver may speak lerobot's units.

    The arm runs in a scheduler worker, so the fake servo bus is not reachable
    from here. Read the action back instead: the driver converts on the way
    out and again on the way in, so a stray conversion anywhere on the env's
    side of the boundary would come back scaled.
    ``test_so101_commands_are_converted_back_to_degrees`` pins the degrees
    themselves, against an arm declared in this process.
    """
    from robot_mocks import mocked_sdks

    with mocked_sdks():
        env = _so101_env()
        try:
            env.reset()
            observation, *_ = env.step(
                np.array([np.pi / 2, 0, 0, 0, 0, 0.25], dtype=np.float32)
            )

            state = observation["state"]
            assert state["arm_joint_position"][0] == pytest.approx(np.pi / 2)
            assert state["gripper_position"][0] == pytest.approx(0.25)
        finally:
            env.close()


@pytest.mark.placement
def test_so101_env_scores_the_distance_to_the_target_configuration():
    from robot_mocks import mocked_sdks

    with mocked_sdks():
        env = _so101_env(target_joint_qpos=[0.0] * 5, reward_threshold=0.05)
        try:
            env.reset()
            _, reward, terminated, _, _ = env.step(np.zeros(6, dtype=np.float32))
            assert reward == pytest.approx(1.0)
            assert terminated

            # The fake arm holds whatever was last written, so a command away
            # from the target is measured as a miss on the next read.
            _, reward, terminated, _, _ = env.step(
                np.array([1.0, 0, 0, 0, 0, 0.0], dtype=np.float32)
            )
            assert reward == pytest.approx(0.0)
            assert not terminated
        finally:
            env.close()


@pytest.mark.placement
def test_so101_env_clips_an_action_to_the_joint_limits():
    from robot_mocks import mocked_sdks

    with mocked_sdks():
        env = _so101_env(joint_limit_low=[-0.5] * 5, joint_limit_high=[0.5] * 5)
        try:
            env.reset()
            observation, *_, info = env.step(
                np.array([10.0, -10.0, 0, 0, 0, 2.0], dtype=np.float32)
            )

            np.testing.assert_allclose(info["executed_action"], [0.5, -0.5, 0, 0, 0, 1])
            env.robot.send_action({"arm": {"joint_position": np.zeros(5)}})
            env.hold_for_takeover()
            np.testing.assert_allclose(env.get_joint_positions(), np.zeros((1, 5)))
            state = observation["state"]
            assert state["arm_joint_position"][0] == pytest.approx(0.5)
            assert state["arm_joint_position"][1] == pytest.approx(-0.5)
            # The gripper is clipped into 0..1 before it is scaled.
            assert state["gripper_position"][0] == pytest.approx(1.0)
        finally:
            env.close()


def test_so101_env_runs_without_hardware_when_dummy():
    """A dummy env samples its own space, so it needs no lerobot at all."""
    from rlinf.envs.real.so101 import SO101ReachEnv

    env = SO101ReachEnv({"is_dummy": True, "target_joint_qpos": [0.0] * 5})
    try:
        observation, _ = env.reset()
        assert observation in env.observation_space
        assert env.robot is None
        env.step(np.zeros(6, dtype=np.float32))
    finally:
        env.close()


def test_so101_reset_gripper_is_optional():
    """An omitted reset gripper target leaves the current opening unchanged."""
    from rlinf.envs.real.so101 import SO101ReachConfig

    config = SO101ReachConfig(target_joint_qpos=[0.0] * 5)

    assert config.reset_gripper_position is None


def test_so101_reach_refuses_a_target_that_is_not_five_joints():
    from rlinf.envs.real.so101 import SO101ReachEnv

    with pytest.raises(ValueError, match="5 arm joints"):
        SO101ReachEnv({"is_dummy": True, "target_joint_qpos": [0.0] * 6})


def test_so101_task_is_registered_with_gymnasium():
    import gymnasium as gym

    import rlinf.envs.real as real

    real.load_tasks()
    assert "SO101ReachEnv-v1" in gym.registry


@pytest.mark.placement
def test_so101_env_resizes_camera_frames_to_the_declared_shape():
    """A camera delivers its native resolution; the space fixes one size."""
    from robot_mocks import mocked_sdks

    with mocked_sdks():
        env = _so101_env(
            robot_info=_robot_info(
                SO101Config(
                    node_rank=0,
                    serial_port="/dev/mock-so101",
                    camera_serials=["MOCK0001"],
                    camera_type="realsense",
                )
            )
        )
        try:
            observation, _ = env.reset()
            frame = observation["frames"]["wrist_1"]
            assert frame.shape == (128, 128, 3)
            assert frame.dtype == np.uint8
            # An observation outside its own space fails Gymnasium's checker.
            assert observation in env.observation_space
        finally:
            env.close()


@pytest.mark.placement
def test_so101_env_omits_frames_entirely_when_no_camera_is_configured():
    """Gymnasium rejects an empty Dict space, so the key is dropped instead."""
    from robot_mocks import mocked_sdks

    with mocked_sdks():
        env = _so101_env()
        try:
            observation, _ = env.reset()
            assert "frames" not in env.observation_space.spaces
            assert "frames" not in observation
            assert observation in env.observation_space
        finally:
            env.close()


@pytest.mark.placement
def test_so101_env_control_can_run_faster_than_camera_capture():
    from robot_mocks import mocked_sdks

    with mocked_sdks():
        env = _so101_env(
            step_frequency=60.0,
            robot_info=_robot_info(
                SO101Config(
                    node_rank=0,
                    serial_port="/dev/mock-so101",
                    camera_serials=["MOCK0001"],
                )
            ),
        )
        try:
            env.reset()
            start = time.monotonic()
            for _ in range(12):
                observation, *_ = env.step(np.zeros(6, dtype=np.float32))
                assert observation in env.observation_space
            # Twelve fresh captures alone would take 0.8 s at the default 15 FPS.
            assert time.monotonic() - start < 0.6
        finally:
            env.close()


@pytest.mark.placement
def test_so101_env_can_connect_without_resetting_then_reset_explicitly():
    from robot_mocks import mocked_sdks

    with mocked_sdks():
        env = _so101_env(reset_joint_qpos=[0.2] * 5, reset_on_init=False)
        try:
            state = env.robot.get_observation()["arm"]
            np.testing.assert_allclose(state["arm_joint_position"], np.zeros(5))
            observation, _ = env.reset()
            np.testing.assert_allclose(
                observation["state"]["arm_joint_position"], [0.2] * 5
            )
        finally:
            env.close()


@pytest.mark.placement
def test_so101_tool_home_uses_the_environment_reset(monkeypatch):
    from robot_mocks import mocked_sdks

    from toolkits.realworld_check.test_so101_env import drive

    commands = iter(["home", "quit"])
    monkeypatch.setattr("builtins.input", lambda _: next(commands))
    with mocked_sdks():
        env = _so101_env(reset_joint_qpos=[0.2] * 5, reset_on_init=False)
        try:
            drive(env, step=0.01, invert=False, reset=False)
            assert env.num_steps == 0
            state = env.robot.get_observation()["arm"]
            np.testing.assert_allclose(state["arm_joint_position"], [0.2] * 5)
        finally:
            env.close()


@pytest.mark.placement
def test_so101_tool_teleop_forwards_gripper_only_and_stationary_commands(monkeypatch):
    from robot_mocks import mocked_sdks

    from toolkits.realworld_check.test_so101_env import teleop

    with mocked_sdks() as made:
        leader = made["lerobot.teleoperators.so_leader"].SO101Leader
        openings = iter([25.0, 50.0, 50.0])

        def get_action(device):
            try:
                opening = next(openings)
            except StopIteration:
                raise KeyboardInterrupt from None
            return {**device.positions, "gripper.pos": opening}

        monkeypatch.setattr(leader, "get_action", get_action)
        env = _so101_env()
        try:
            teleop(env, "/dev/mock-leader", "leader")
            assert env.num_steps == 3
            state = env.robot.get_observation()["arm"]
            assert state["end_effector"]["state"][0] == pytest.approx(0.5)
        finally:
            env.close()


def _piper_env(robot_info=None, **overrides):
    """Build a Piper reach env against the faked pyAgxArm SDK."""
    from rlinf.envs.real.piper import PiperReachEnv

    settings = {
        "target_joint_qpos": [0.0] * 6,
        # Do not pace the test at the real 10 Hz control rate.
        "step_frequency": 1000.0,
        # Headless: there is no display to show frames on.
        "enable_camera_player": False,
    }
    settings.update(overrides)
    return PiperReachEnv(
        settings,
        env_idx=0,
        robot_info=robot_info or _robot_info(PiperConfig(node_rank=0)),
    )


def test_a_hardware_type_resolves_without_importing_the_robot_package():
    """The lookup loads the modules that register hardware configs.

    In a subprocess, because this one has already imported them.
    """
    import pathlib
    import subprocess
    import sys

    program = (
        "import sys\n"
        "from rlinf.scheduler.cluster.config import ClusterConfig\n"
        "from rlinf.scheduler.hardware import NodeHardwareConfig\n"
        "assert not [m for m in sys.modules if m.startswith('rlinf.robotics')]\n"
        "assert not NodeHardwareConfig._hardware_config_registry\n"
        "from omegaconf import OmegaConf\n"
        "cfg = OmegaConf.create({'num_nodes': 1, 'component_placement':"
        " {'env': {'node_group': 'f', 'placement': 0}}, 'node_groups':"
        " [{'label': 'f', 'node_ranks': 0, 'hardware': {'type': 'Franka',"
        " 'configs': [{'robot_ip': '0.0.0.0', 'node_rank': 0}]}}]})\n"
        "hw = ClusterConfig.from_dict_cfg(cfg).node_groups[0].hardware\n"
        "print(type(hw.configs[0]).__name__)\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", program],
        capture_output=True,
        text=True,
        cwd=str(pathlib.Path(__file__).resolve().parents[2]),
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "FrankaConfig", done.stdout


def test_entry_points_reach_realworldenv_through_its_package():
    """``rlinf.envs.real`` registers its Gymnasium tasks from ``__getattr__``.

    Reaching ``RealWorldEnv`` at ``rlinf.envs.real.env`` bypasses that.
    """
    import pathlib
    import re

    root = pathlib.Path(__file__).resolve().parents[2]
    offenders = []
    for path in list((root / "examples").rglob("*.py")) + list(
        (root / "toolkits").rglob("*.py")
    ):
        if re.search(r"^from rlinf\.envs\.real\.env import", path.read_text(), re.M):
            offenders.append(str(path.relative_to(root)))

    assert offenders == [], (
        "import RealWorldEnv from rlinf.envs.real, not rlinf.envs.real.env: "
        f"{offenders}"
    )


@pytest.mark.placement
def test_piper_env_runs_a_whole_episode_against_a_faked_arm():
    from robot_mocks import mocked_sdks

    with mocked_sdks():
        env = _piper_env(max_num_steps=3)
        try:
            observation, _ = env.reset()
            assert set(observation["state"]) == {
                "arm_joint_position",
                "tcp_pose",
                "gripper_position",
            }
            assert observation["state"]["arm_joint_position"].shape == (6,)
            assert observation["state"]["tcp_pose"].shape == (7,)

            # The gripper axis is 0..1, not -1..1.
            assert env.action_space.shape == (7,)
            assert env.action_space.low[6] == pytest.approx(0.0)
            assert env.action_space.high[6] == pytest.approx(1.0)
            assert [(part.name, part.width) for part in env.action_parts()] == [
                ("arm", 6),
                ("end_effector", 1),
            ]

            for _ in range(3):
                _, _, _, truncated, _ = env.step(np.zeros(7, dtype=np.float32))
            assert truncated, "the episode should truncate at max_num_steps"
        finally:
            env.close()


@pytest.mark.placement
def test_piper_env_commands_reach_the_arm_in_radians():
    """pyAgxArm takes radians, so nothing on this path rescales them.

    The arm runs in a scheduler worker, so the fake CAN session is not
    reachable from here; the action is read back instead.
    ``test_piper_commands_go_out_in_radians_and_are_held_to_the_travel`` and
    ``test_piper_gripper_rides_the_arm_connection`` pin what reaches the SDK,
    against an arm declared in this process.
    """
    from robot_mocks import mocked_sdks

    with mocked_sdks():
        env = _piper_env()
        try:
            env.reset()
            observation, *_ = env.step(
                np.array([0.5, 1.0, -1.0, 0, 0, 0, 0.25], dtype=np.float32)
            )

            state = observation["state"]
            assert state["arm_joint_position"] == pytest.approx(
                [0.5, 1.0, -1.0, 0.0, 0.0, 0.0]
            )
            assert state["gripper_position"][0] == pytest.approx(0.25)
        finally:
            env.close()


@pytest.mark.placement
def test_piper_env_clips_an_action_to_the_joint_limits():
    from robot_mocks import mocked_sdks

    with mocked_sdks():
        env = _piper_env(joint_limit_low=[-0.5] * 6, joint_limit_high=[0.5] * 6)
        try:
            env.reset()
            observation, *_ = env.step(
                np.array([10.0, -10.0, 0, 0, 0, 0, 2.0], dtype=np.float32)
            )

            joints = observation["state"]["arm_joint_position"]
            assert joints[0] == pytest.approx(0.5)
            # The env bound is looser than the arm's, so the arm holds joint 2
            # at the travel its firmware accepts.
            assert joints[1] == pytest.approx(0.0)
            assert observation["state"]["gripper_position"][0] == pytest.approx(1.0)
        finally:
            env.close()


@pytest.mark.placement
def test_piper_env_scores_the_distance_to_the_target_configuration():
    from robot_mocks import mocked_sdks

    with mocked_sdks():
        env = _piper_env(target_joint_qpos=[0.0] * 6, reward_threshold=0.05)
        try:
            env.reset()
            _, reward, terminated, _, _ = env.step(np.zeros(7, dtype=np.float32))
            assert reward == pytest.approx(1.0)
            assert terminated

            # The fake arm holds whatever was last written, so a command away
            # from the target is measured as a miss on the next read.
            _, reward, terminated, _, _ = env.step(
                np.array([1.0, 0, 0, 0, 0, 0, 0.0], dtype=np.float32)
            )
            assert reward == pytest.approx(0.0)
            assert not terminated
        finally:
            env.close()


def test_piper_env_runs_without_hardware_when_dummy():
    """A dummy env samples its own space, so it needs no pyAgxArm at all."""
    from rlinf.envs.real.piper import PiperReachEnv

    env = PiperReachEnv({"is_dummy": True, "target_joint_qpos": [0.0] * 6})
    try:
        observation, _ = env.reset()
        assert observation in env.observation_space
        assert env.robot is None
        env.step(np.zeros(7, dtype=np.float32))
    finally:
        env.close()


@pytest.mark.placement
def test_piper_env_without_a_gripper_has_a_six_wide_action():
    from robot_mocks import mocked_sdks

    with mocked_sdks():
        env = _piper_env(
            robot_info=_robot_info(PiperConfig(node_rank=0, with_gripper=False))
        )
        try:
            observation, _ = env.reset()
            assert "gripper_position" not in observation["state"]
            assert [part.name for part in env.action_parts()] == ["arm"]
            assert env.action_space.shape == (6,)
            observation, *_ = env.step(np.zeros(6, dtype=np.float32))
            assert observation in env.observation_space
        finally:
            env.close()


def test_piper_reach_refuses_a_target_that_is_not_six_joints():
    from rlinf.envs.real.piper import PiperReachEnv

    with pytest.raises(ValueError, match="6 arm joints"):
        PiperReachEnv({"is_dummy": True, "target_joint_qpos": [0.0] * 5})


def test_piper_task_is_registered_with_gymnasium():
    import gymnasium as gym

    import rlinf.envs.real as real

    real.load_tasks()
    assert "PiperReachEnv-v1" in gym.registry


@pytest.mark.placement
def test_piper_env_resizes_camera_frames_to_the_declared_shape():
    from robot_mocks import mocked_sdks

    with mocked_sdks():
        env = _piper_env(
            robot_info=_robot_info(
                PiperConfig(
                    node_rank=0, camera_serials=["MOCK0001"], camera_type="realsense"
                )
            )
        )
        try:
            observation, _ = env.reset()
            frame = observation["frames"]["wrist_1"]
            assert frame.shape == (128, 128, 3)
            assert frame.dtype == np.uint8
            assert observation in env.observation_space
        finally:
            env.close()


def _yam_env(**overrides):
    """Build a dual YAM env against the faked i2rt and RealSense SDKs."""
    from rlinf.envs.real.yam import DualYamJointEnv
    from rlinf.robotics import DualYamConfig

    settings = {
        "joint_limit_min": [[-2.61799, 0.0, 0.0, -1.69297, -1.5708, -2.0944]] * 2,
        "joint_limit_max": [[3.14159, 3.66519, 3.14159, 1.5708, 1.5708, 2.0944]] * 2,
        "max_joint_delta": 0.05,
        # Do not pace the test at the real 30 Hz control rate.
        "step_frequency": 1000.0,
        # The fake cameras capture 64x48.
        "image_height": 48,
        "image_width": 64,
        "manual_episode_control_only": True,
    }
    settings.update(overrides)
    hardware = DualYamConfig(
        node_rank=0,
        left_can_channel="can0",
        right_can_channel="can1",
        camera_serials=["MOCK0001", "MOCK0002", "MOCK0003"],
        disable_validate=True,
    )
    return DualYamJointEnv(settings, robot_info=_robot_info(hardware))


@pytest.mark.placement
def test_yam_env_holds_each_command_to_a_step_per_tick():
    """A far target moves one step a tick; a non-finite one holds both arms."""
    from robot_mocks import mocked_sdks

    with mocked_sdks():
        env = _yam_env()
        try:
            observation, _ = env.reset()
            assert observation["state"]["joint_position"].shape == (14,)
            assert set(observation["frames"]) == {"top_rgb", "left_rgb", "right_rgb"}

            target = np.zeros(14, dtype=np.float32)
            target[[0, 7]] = 0.5
            target[[6, 13]] = 1.5
            observation, _, _, _, info = env.step(target)
            state = observation["state"]["joint_position"]
            assert info["action_clipped"]
            assert state[[0, 7]] == pytest.approx([0.05, 0.05])
            assert state[[6, 13]] == pytest.approx([1.0, 1.0])

            target[2] = np.nan
            observation, _, _, _, info = env.step(target)
            assert info["action_rejected"] == "non_finite_action"
            assert observation["state"]["joint_position"] == pytest.approx(state)
        finally:
            env.close()


@pytest.mark.placement
def test_yam_env_lets_a_joint_past_its_limit_move_back_but_not_further():
    """A joint read past a task limit is not locked out of every command.

    The fake arm rests at zero, so a J2 lower limit of 0.05 starts it outside.
    """
    from robot_mocks import mocked_sdks

    lower = [[-2.61799, 0.05, 0.0, -1.69297, -1.5708, -2.0944]] * 2
    with mocked_sdks():
        env = _yam_env(joint_limit_min=lower)
        try:
            env.reset()
            target = np.zeros(14, dtype=np.float32)
            target[[1, 8]] = -0.5
            observation, _, _, _, info = env.step(target)
            assert info["action_rejected"] is None
            assert observation["state"]["joint_position"][[1, 8]] == pytest.approx(
                [0.0, 0.0]
            )

            target[[1, 8]] = 0.5
            observation, *_ = env.step(target)
            assert observation["state"]["joint_position"][[1, 8]] == pytest.approx(
                [0.05, 0.05]
            )
        finally:
            env.close()


@pytest.mark.placement
@pytest.mark.parametrize("broken_side", ["left", "right"])
def test_a_dropped_pico_holds_both_yam_arms_until_both_grips_release(broken_side):
    """Either controller dropping out holds both arms, even the one still valid.

    Neither arm drives again until both grips have been let go together.
    """
    import time

    from robot_mocks import mocked_sdks
    from robot_mocks.arms import FreeToolKinematics
    from robot_mocks.teleop import pico_packet

    with mocked_sdks():
        from rlinf.envs.real.wrappers import build_stack
        from rlinf.robotics.parts.transports import pico as transport

        zmq = transport.zmq
        base = _yam_env()
        base.arm_kinematics = lambda side: FreeToolKinematics()
        env = build_stack(
            base,
            {
                "teleop": [{"pico": {"drives": "left"}}, {"pico": {"drives": "right"}}],
                "no_gripper": False,
                "pico": {"zmq_addr": "tcp://x:1"},
                "yam_episode": {"wait_for_record_button": False},
            },
        )

        def tick(frame):
            zmq.frame = frame
            time.sleep(0.05)
            return env.step(np.zeros(14, dtype=np.float32))[-1]

        held = {"grip": 1.0}
        broken = {"orientation": [0.0, 0.0, 0.0, 0.0]}
        healthy_side = "right" if broken_side == "left" else "left"
        moved = {**held, "position": [0.0, 0.0, -0.1]}
        try:
            zmq.frame = pico_packet()
            env.reset()
            assert tick(pico_packet())["pico_fault"] is None
            assert tick(pico_packet(**{healthy_side: held}))[healthy_side]

            measured = base.get_joint_positions().copy()
            info = tick(
                pico_packet(
                    {"X": True, "A": True},
                    **{broken_side: broken, healthy_side: moved},
                )
            )
            assert info["pico_fault"]
            assert not info[healthy_side]
            assert np.allclose(info["accepted_action"], measured)

            info = tick(pico_packet(**{broken_side: broken, healthy_side: moved}))
            assert not info[healthy_side]
            assert np.allclose(info["accepted_action"], measured)

            info = tick(pico_packet(**{healthy_side: moved}))
            assert info["pico_fault"] is not None and not info[healthy_side]

            assert tick(pico_packet())["pico_fault"] is None
            assert tick(pico_packet(**{healthy_side: held}))[healthy_side]
        finally:
            env.close()


@pytest.mark.placement
@pytest.mark.parametrize("left_slow", [False, True])
def test_yam_pico_checks_successful_targets_after_both_ik_solves(left_slow):
    import time

    from robot_mocks import mocked_sdks
    from robot_mocks.arms import FreeToolKinematics
    from robot_mocks.teleop import pico_packet

    class SlowKinematics(FreeToolKinematics):
        max_solve_s = 0.03
        slow = False

        def solve(self, target, seed, gripper):
            if self.slow:
                time.sleep(0.15)
            return super().solve(target, seed, gripper)

    with mocked_sdks():
        from rlinf.envs.real.wrappers import build_stack
        from rlinf.robotics.parts.transports import pico as transport

        solvers = {side: SlowKinematics() for side in ("left", "right")}
        base = _yam_env()
        base.arm_kinematics = lambda side: solvers[side]
        env = build_stack(
            base,
            {
                "teleop": [{"pico": {"drives": "left"}}, {"pico": {"drives": "right"}}],
                "no_gripper": False,
                "pico": {"zmq_addr": "tcp://x:1", "max_tick_s": 0.1},
                "yam_episode": {"wait_for_record_button": False},
            },
        )

        def tick(frame):
            transport.zmq.frame = frame
            time.sleep(0.05)
            return env.step(np.zeros(14, dtype=np.float32))[-1]

        held = {"grip": 1.0}
        moved = {**held, "position": [0.0, 0.0, -0.1]}
        try:
            transport.zmq.frame = pico_packet()
            env.reset()
            assert tick(pico_packet())["pico_fault"] is None
            assert tick(pico_packet(left=held, right=held))["left"]
            measured = base.get_joint_positions().copy()
            solvers["left"].slow = left_slow
            solvers["right"].slow = True
            info = tick(pico_packet(left=moved, right=moved))
            assert info["right_ik_fault"] == "solve_timeout"
            if left_slow:
                assert info["left_ik_fault"] == "solve_timeout"
                assert info["pico_fault"] is None
            else:
                assert info["pico_fault"] == "left:stale_after_ik"
                assert not info["left"] and not info["right"]
            assert np.allclose(info["accepted_action"], measured)
        finally:
            env.close()


def test_so101_leader_reports_radians_and_a_zero_to_one_grip():
    """The leader is the same servos as the follower, so it converts alike."""
    from robot_mocks import mocked_sdks

    with mocked_sdks():
        from rlinf.robotics.parts.teleop import SO101Leader

        leader = SO101Leader(port="/dev/mock-leader", calibration_id="lead")
        leader.connect()
        try:
            leader._device.positions.update(
                {"shoulder_pan.pos": 90.0, "gripper.pos": 40.0}
            )
            reading = leader.get_observation()
            assert reading["joint_position"][0] == pytest.approx(np.pi / 2)
            assert reading["grip"][0] == pytest.approx(0.4)
            leader.set_dagger_control_mode("manual")
            leader._device.positions["shoulder_pan.pos"] = np.nan
            with pytest.raises(RuntimeError, match="invalid initial reading"):
                leader.get_observation()
            # It never reaches lerobot's interactive calibration.
            assert leader._device.calibrate_calls == 0
        finally:
            leader.disconnect()


def test_so101_leader_releases_the_servo_bus():
    """lerobot spells release ``disconnect``, which the base class does not try.

    The device overrides ``_release`` for exactly that reason. Without this the
    serial port would leak on every disconnect and nothing would say so.
    """
    from robot_mocks import mocked_sdks

    with mocked_sdks():
        from rlinf.robotics.parts.teleop import SO101Leader

        leader = SO101Leader(port="/dev/mock-leader")
        leader.connect()
        handle = leader._device
        assert handle.is_connected
        leader.disconnect()
        assert not handle.is_connected


@pytest.mark.parametrize(
    "message,retry",
    [
        ("Missing motor IDs:\n  - 3", True),
        ("Missing motor IDs:\nMotors with incorrect model numbers:", False),
        ("[RxPacketError] Overheat error!", False),
        ("[RxPacketError] Overload error!", False),
    ],
)
def test_so101_leader_retries_missing_responses_but_propagates_faults(
    monkeypatch, message, retry
):
    """Only recoverable vendor errors may consume another connection attempt."""
    from robot_mocks import mocked_sdks

    from rlinf.robotics.parts.teleop.so101_leader import SO101Leader

    with mocked_sdks() as made:
        vendor = made["lerobot.teleoperators.so_leader"].SO101Leader
        original_connect = vendor.connect
        attempts = []

        def connect(device, *args, **kwargs):
            attempts.append(1)
            if len(attempts) == 1:
                raise RuntimeError(message)
            return original_connect(device, *args, **kwargs)

        monkeypatch.setattr(vendor, "connect", connect)
        leader = SO101Leader(port="/dev/mock-leader")
        if retry:
            leader.connect()
            leader.disconnect()
            assert len(attempts) == 2
        else:
            with pytest.raises(RuntimeError, match="RxPacketError|Missing motor IDs"):
                leader.connect()
            assert len(attempts) == 1


def test_so101_leader_closes_a_partially_connected_bus_before_retry(monkeypatch):
    """A failed handshake cannot leave the serial handle open for the retry."""
    from robot_mocks import mocked_sdks

    from rlinf.robotics.parts.teleop.so101_leader import SO101Leader

    with mocked_sdks() as made:
        vendor = made["lerobot.teleoperators.so_leader"].SO101Leader
        original_connect = vendor.connect
        original_disconnect = vendor.disconnect
        attempts = []
        forced_disconnects = []
        cleanup_failure = True

        def disconnect(device, *args, **kwargs):
            nonlocal cleanup_failure
            if cleanup_failure:
                cleanup_failure = False
                raise RuntimeError("torque disable failed")
            return original_disconnect(device, *args, **kwargs)

        def connect(device, *args, **kwargs):
            attempts.append(1)
            if len(attempts) == 1:
                device.is_connected = True
                device.bus.is_connected = True

                def force_disconnect(*, disable_torque=True):
                    forced_disconnects.append(disable_torque)
                    device.bus.is_connected = False

                device.bus.disconnect = force_disconnect
                raise RuntimeError("Missing motor IDs:\n  - 3")
            if device.bus.is_connected:
                raise ConnectionError("serial handle is still open")
            return original_connect(device, *args, **kwargs)

        monkeypatch.setattr(vendor, "connect", connect)
        monkeypatch.setattr(vendor, "disconnect", disconnect)
        leader = SO101Leader(port="/dev/mock-leader")
        leader.connect()
        try:
            assert len(attempts) == 2
            assert forced_disconnects == [False]
        finally:
            leader.disconnect()


def test_so101_leader_refuses_an_uncalibrated_arm():
    from robot_mocks import mocked_sdks

    with mocked_sdks() as made:
        from rlinf.robotics.parts.teleop import SO101Leader

        fake = made["lerobot.teleoperators.so_leader"].SO101Leader
        fake.calibrated = False
        try:
            leader = SO101Leader(port="/dev/mock-leader")
            with pytest.raises(RuntimeError, match="no calibration") as raised:
                leader.connect()
            # The refusal has to be actionable: the operator should be able to
            # copy a command out of it rather than go looking for one.
            assert "--calibrate" in str(raised.value)
        finally:
            fake.calibrated = True


def test_so101_leader_calibrates_when_the_caller_asks():
    """The standalone entry point has a terminal, so it may opt in."""
    from robot_mocks import mocked_sdks

    with mocked_sdks() as made:
        from rlinf.robotics.parts.teleop import SO101Leader

        fake = made["lerobot.teleoperators.so_leader"].SO101Leader
        fake.calibrated = False
        try:
            leader = SO101Leader(port="/dev/mock-leader", calibrate=True)
            # The same arm that refuses above now opens, because calibration
            # is allowed to run.
            leader.connect()
            assert leader.is_connected
            leader.disconnect()
        finally:
            fake.calibrated = True


def test_so101_leader_only_drives_once_the_operator_moves_it():
    """A leader resting in its holder must not take control from the policy."""
    from rlinf.robotics.parts.teleop import SO101Leader

    binding = SO101Leader(port="/dev/unused", movement_epsilon=0.01)
    at_rest = {"joint_position": np.zeros(5), "grip": np.array([0.0])}
    context = {"joint_positions": np.zeros((1, 5))}

    assert not binding.action(at_rest, context).driving

    moved = {"joint_position": np.array([0.5, 0, 0, 0, 0]), "grip": np.array([0.7])}
    sample = binding.action(moved, context)
    assert sample.driving
    # The leader's pose is the follower's target, joint for joint.
    assert sample.parts["arm"] == pytest.approx(moved["joint_position"])
    # And the grip stays on the 0..1 axis the SO-101 env opens over.
    assert sample.parts["end_effector"][0] == pytest.approx(0.7)


@pytest.mark.placement
def test_so101_env_is_driven_by_its_leader():
    from robot_mocks import mocked_sdks

    with mocked_sdks():
        import gymnasium as gym

        import rlinf.envs.real as real

        real.load_tasks()
        env = gym.make(
            "SO101ReachEnv-v1",
            override_cfg={
                "step_frequency": 1000.0,
                "enable_camera_player": False,
            },
            worker_info=None,
            env_idx=0,
            env_cfg={
                "teleop": [{"so101_leader": {"port": "/dev/mock-leader"}}],
                "so101_episode_wrapper": "start_end",
                "no_gripper": False,
                "use_relative_frame": False,
            },
            robot_info=_robot_info(
                SO101Config(
                    node_rank=0, serial_port="/dev/mock-so101", calibration_id="bench"
                )
            ),
        )
        try:
            env.reset()
            leader = list(env.get_wrapper_attr("device").group.devices)[0]
            assert leader._device.positions["shoulder_pan.pos"] == pytest.approx(0.0)
            assert leader._device.torque_enabled
            policy_action = np.zeros(6, dtype=np.float32)

            observation, *_ = env.step(policy_action)
            assert observation["state"]["arm_joint_position"] == pytest.approx(
                np.zeros(5)
            )

            # The SO-101 episode wrapper owns the pre-recording hold action;
            # leader intervention is applied once recording has started.
            env.set_wrapper_attr("_recording", True)
            leader._device.positions.update(
                {"shoulder_pan.pos": 45.0, "gripper.pos": 80.0}
            )
            observation, *_ = env.step(policy_action)
            assert observation["state"]["arm_joint_position"][0] == pytest.approx(
                np.deg2rad(45.0), abs=1e-4
            )
            assert observation["state"]["gripper_position"][0] == pytest.approx(0.8)
        finally:
            env.close()


@pytest.mark.parametrize(
    "path",
    [
        "evaluations/realworld/realworld_pnp_eval.yaml",
        "evaluations/realworld/realworld_pnp_eval_dreamzero.yaml",
        "evaluations/realworld/realworld_pnp_eval_pi05_sft_RTC.yaml",
        "examples/embodiment/config/realworld_pnp_dagger_openpi.yaml",
        "examples/embodiment/config/realworld_pnp_rlpd_cnn_async.yaml",
        "examples/reward/config/realworld_teleop.yaml",
    ],
)
def test_pnp_examples_discover_cameras_without_serial_placeholders(path):
    import yaml
    from robot_mocks import mocked_sdks

    from rlinf.robotics import FrankaConfig
    from rlinf.robotics.parts.cameras import BaseCamera

    root = Path(__file__).resolve().parents[2]
    doc = yaml.safe_load((root / path).read_text())
    entries = [
        config
        for group in doc["cluster"]["node_groups"]
        if group.get("hardware", {}).get("type") == "Franka"
        for config in group["hardware"]["configs"]
    ]
    assert entries
    with mocked_sdks():
        discovered = sorted(BaseCamera.backend("realsense").discover())
        assert discovered
        for entry in entries:
            assert "camera_serials" not in entry
            config = FrankaConfig(**entry)
            resources = RobotDiscovery.registry["Franka"].discovery_cls.enumerate(
                config.node_rank, [config]
            )
            assert resources.infos[0].config.camera_serials == discovered


def test_shipped_realworld_task_overrides_contain_no_hardware_fields():
    import yaml

    load_tasks()
    hardware_fields = {
        field.name
        for registration in RobotDiscovery.registry.values()
        for field in dataclasses.fields(registration.config_cls)
    }
    root = Path(__file__).resolve().parents[2]
    offenders = []

    def check(node, path):
        if isinstance(node, dict):
            for key, value in node.items():
                if key == "override_cfg" and isinstance(value, dict):
                    overlap = hardware_fields.intersection(value)
                    if overlap:
                        offenders.append((str(path.relative_to(root)), sorted(overlap)))
                check(value, path)
        elif isinstance(node, list):
            for value in node:
                check(value, path)

    for directory in (
        "examples",
        "evaluations",
        "tests",
    ):
        for path in (root / directory).rglob("*.yaml"):
            check(yaml.safe_load(path.read_text()), path)
    assert offenders == []


@pytest.mark.parametrize(
    "robot_type,env_id,hardware,frames,action_width",
    [
        (
            "Franka",
            "FrankaEnv-v1",
            {"camera_serials": ["MOCK0001"], "end_effector_type": "ruiyan_hand"},
            ["wrist_1"],
            12,
        ),
        (
            "DualFranka",
            "DualFrankaJointEnv-v1",
            {
                "base_camera_serials": ["MOCK0001"],
                "left_camera_serials": ["MOCK0002"],
                "right_camera_serials": [],
            },
            ["base_0_rgb", "left_wrist_0_rgb"],
            16,
        ),
        (
            "SO101",
            "SO101ReachEnv-v1",
            {
                "serial_port": "/dev/bench",
                "calibration_id": "bench",
                "camera_serials": ["MOCK0001", "MOCK0002"],
            },
            ["wrist_1", "wrist_2"],
            6,
        ),
        (
            "Piper",
            "PiperReachEnv-v1",
            {"model": "piper_h", "with_gripper": False, "camera_serials": []},
            [],
            6,
        ),
        (
            "GimArm",
            "GimArmPegInsertionEnv-v1",
            {
                "arm_variant": "gim_arm",
                "enable_gripper": False,
                "camera_serials": ["MOCK0001"],
            },
            ["wrist_1"],
            7,
        ),
        (
            "DOSW1",
            "DOSW1PickEnv-v1",
            {"robot_url": "bench", "camera_serials": ["MOCK0001"]},
            ["cam_front"],
            14,
        ),
        ("Turtle2", "ButtonEnv-v1", {"camera_ids": [0, 2]}, ["wrist_1", "wrist_2"], 7),
    ],
)
def test_task_schema_uses_enumerated_hardware_without_changing_it(
    robot_type, env_id, hardware, frames, action_width
):
    from robot_mocks import mocked_sdks

    load_tasks()
    registration = RobotDiscovery.registry[robot_type]
    config = registration.config_cls(node_rank=0, **hardware)
    with mocked_sdks():
        resources = registration.discovery_cls.enumerate(0, [config])
        info = resources.infos[0]
        before = pickle.dumps(info)
        env = gym.make(
            env_id,
            override_cfg={"is_dummy": True, "enable_camera_player": False}
            if robot_type != "Turtle2"
            else {"is_dummy": True},
            worker_info=None,
            robot_info=info,
            env_idx=0,
            env_cfg={
                "teleop": "none",
                "no_gripper": False,
                "use_relative_frame": False,
            },
        )
        try:
            observation, _ = env.reset(seed=3)
            assert sorted(observation.get("frames", {})) == sorted(frames)
            assert env.action_space.shape == (action_width,)
            assert pickle.dumps(info) == before
            assert not set(hardware) & {
                field.name for field in dataclasses.fields(env.unwrapped.config)
            }
            if robot_type == "Piper":
                assert info.model == "Piper"
                assert info.config.model == "piper_h"
        finally:
            env.close()


@pytest.mark.parametrize(
    "field,value",
    [
        ("port", "/dev/wrong-arm"),
        ("serial_port", "/dev/wrong-arm"),
        ("camera_serials", ["wrong-camera"]),
        ("calibration_id", "wrong-id"),
    ],
)
def test_task_overrides_cannot_redirect_the_allocated_robot(field, value):
    from rlinf.envs.real.so101 import SO101ReachEnv

    with pytest.raises(TypeError, match=field):
        SO101ReachEnv({"is_dummy": True, field: value})


def test_env_rejects_wrong_hardware_before_opening_an_arm(monkeypatch):
    from rlinf.envs.real.so101 import SO101ReachEnv
    from rlinf.robotics import PiperConfig, RobotInfo, SO101Robot

    build = Mock()
    monkeypatch.setattr(SO101Robot, "build", build)
    info = RobotInfo(type="Piper", model="Piper", config=PiperConfig(node_rank=0))
    with pytest.raises(TypeError, match="Expected SO101Config"):
        SO101ReachEnv({}, robot_info=info)
    build.assert_not_called()


def test_real_env_requires_a_robot_descriptor(monkeypatch):
    from rlinf.envs.real.so101 import SO101ReachEnv
    from rlinf.robotics import SO101Robot

    build = Mock()
    monkeypatch.setattr(SO101Robot, "build", build)
    with pytest.raises(ValueError, match="Supply robot_info"):
        SO101ReachEnv({})
    build.assert_not_called()


@pytest.mark.parametrize("controller_node_rank", [None, 7])
@pytest.mark.parametrize("compliance", [None, {}, {"max_step": 0.02}])
def test_franka_preserves_hardware_and_placement_at_construction(
    monkeypatch, controller_node_rank, compliance
):
    from rlinf.envs.real.franka import FrankaEnv
    from rlinf.robotics import FrankaConfig, FrankaRobot, RobotInfo

    config = FrankaConfig(
        node_rank=3,
        robot_ip="bench",
        controller_node_rank=controller_node_rank,
        camera_node_rank=5,
        camera_type="zed",
        camera_serials=["camera"],
        end_effector_type="ruiyan_hand",
        end_effector_config={"port": "/dev/hand"},
        compliance=compliance,
    )
    info = RobotInfo(type="Franka", model="Franka", config=config)
    before = pickle.dumps(info)
    build = Mock(side_effect=RuntimeError("stop before opening hardware"))
    monkeypatch.setattr(FrankaRobot, "build", build)
    with pytest.raises(RuntimeError, match="stop before opening hardware"):
        FrankaEnv(
            {},
            robot_info=info,
            worker_info=SimpleNamespace(cluster_node_rank=3, rank=2),
            env_idx=4,
        )
    kwargs = build.call_args.kwargs
    assert kwargs["robot_ip"] == "bench"
    assert kwargs["node_rank"] == (3 if controller_node_rank is None else 7)
    assert kwargs["camera_node_rank"] == 5
    assert kwargs["worker_rank"] == 2
    assert kwargs["env_idx"] == 4
    assert kwargs["end_effector_type"] == "ruiyan_hand"
    assert kwargs["end_effector_config"] == {"port": "/dev/hand"}
    assert kwargs["compliance"] == compliance
    camera = kwargs["cameras"]["wrist_1"]
    assert camera.serial_number == "camera"
    assert camera.camera_type == "zed"
    assert pickle.dumps(info) == before


@pytest.mark.parametrize(
    "shared,left,right,expected_left,expected_right",
    [
        (None, None, None, None, None),
        ({"max_step": 0.02}, None, None, {"max_step": 0.02}, {"max_step": 0.02}),
        (
            {"translational_stiffness": 900},
            {"max_step": 0.02},
            {},
            {"max_step": 0.02},
            {},
        ),
        ({"max_step": 0.02}, {}, None, {}, {"max_step": 0.02}),
    ],
)
def test_dual_franka_preserves_shared_and_per_arm_compliance(
    monkeypatch, shared, left, right, expected_left, expected_right
):
    from rlinf.envs.real.franka.dual_franka_tcp import DualFrankaTCPEnv
    from rlinf.robotics import DualFrankaRobot
    from rlinf.scheduler.hardware import NodeHardwareConfig

    hardware = NodeHardwareConfig(
        type="DualFranka",
        configs=[
            {
                "node_rank": 0,
                "left_robot_ip": "10.0.0.1",
                "right_robot_ip": "10.0.0.2",
                "compliance": shared,
                "left_compliance": left,
                "right_compliance": right,
            }
        ],
    )
    info = _robot_info(pickle.loads(pickle.dumps(hardware.configs[0])))
    before = pickle.dumps(info)
    build = Mock(side_effect=RuntimeError("stop before opening hardware"))
    monkeypatch.setattr(DualFrankaRobot, "build", build)
    with pytest.raises(RuntimeError, match="stop before opening hardware"):
        DualFrankaTCPEnv({}, robot_info=info)
    assert build.call_args.kwargs["left_compliance"] == expected_left
    assert build.call_args.kwargs["right_compliance"] == expected_right
    assert pickle.dumps(info) == before


@pytest.mark.parametrize("has_robot", [False, True])
def test_worker_passes_robot_descriptors_and_allows_dummy_cpu_placement(has_robot):
    from omegaconf import OmegaConf

    from rlinf.envs.real import RealWorldEnv
    from rlinf.robotics import RobotInfo, SO101Config
    from rlinf.scheduler.hardware import HardwareInfo

    allocated = (
        RobotInfo(
            type="SO101",
            model="SO101",
            config=SO101Config(node_rank=0, camera_serials=["camera"]),
        )
        if has_robot
        else HardwareInfo(type="CPU", model="CPU")
    )
    wrapper = RealWorldEnv.__new__(RealWorldEnv)
    wrapper.worker_info = SimpleNamespace(
        hardware_infos=[allocated], cluster_node_rank=0, rank=0
    )
    wrapper.override_cfg = {"is_dummy": True, "enable_camera_player": False}
    wrapper.cfg = OmegaConf.create(
        {"init_params": {"id": "SO101ReachEnv-v1"}, "teleop": "none"}
    )
    env = wrapper._create_env(0)
    try:
        observation, _ = env.reset()
        assert bool(observation.get("frames")) is has_robot
        assert env.unwrapped.robot_info is (allocated if has_robot else None)
    finally:
        env.close()


@pytest.fixture
def so101_tool(monkeypatch):
    from robot_mocks import mocked_sdks

    from rlinf.envs.real import so101
    from rlinf.robotics import SO101Config
    from toolkits.realworld_check import test_so101_env as tool

    for field in dataclasses.fields(SO101Config):
        monkeypatch.delenv(field.name.upper(), raising=False)
    constructor = Mock(return_value=Mock())
    monkeypatch.setattr(so101, "SO101ReachEnv", constructor)
    monkeypatch.setattr(tool, "drive", Mock())

    def run(*flags):
        monkeypatch.setattr(sys, "argv", ["test_so101_env", *flags])
        with mocked_sdks():
            tool.main()

    return run, constructor


@pytest.mark.parametrize(
    "flags,port,calibration,player",
    [
        ([], "/dev/from-env", "from-env", False),
        (
            ["--port", "/dev/from-env", "--id", "from-cli", "--enable-camera-player"],
            "/dev/from-env",
            "from-cli",
            True,
        ),
    ],
)
def test_so101_tool_enumerates_environment_and_cli_settings(
    monkeypatch, so101_tool, flags, port, calibration, player
):
    monkeypatch.setenv("SERIAL_PORT", "/dev/from-env")
    monkeypatch.setenv("CALIBRATION_ID", "from-env")
    monkeypatch.setenv("CAMERA_SERIALS", "MOCK0001,MOCK0002")
    monkeypatch.setenv("MAX_RELATIVE_TARGET", "12")
    run, constructor = so101_tool
    run(*flags)
    config = constructor.call_args.kwargs["robot_info"].config
    assert config.serial_port == port
    assert config.calibration_id == calibration
    assert config.camera_serials == ["MOCK0001", "MOCK0002"]
    assert config.max_relative_target == 12
    assert constructor.call_args.args[0]["enable_camera_player"] is player
    assert constructor.call_args.args[0]["step_frequency"] == 30.0
    assert constructor.call_args.args[0]["reset_on_init"] is False
    assert constructor.call_args.args[0]["reset_joint_speed"] == pytest.approx(
        np.deg2rad(30)
    )
    constructor.return_value.close.assert_called_once_with()


@pytest.mark.parametrize("fps", [15, 60])
def test_so101_tool_passes_the_requested_control_rate(so101_tool, fps):
    run, constructor = so101_tool
    run("--fps", str(fps))
    assert constructor.call_args.args[0]["step_frequency"] == fps


def test_so101_tool_passes_reset_speed_and_skips_startup_reset(so101_tool):
    from toolkits.realworld_check import test_so101_env as tool

    run, constructor = so101_tool
    run("--reset-speed", "10", "--no-reset")
    config = constructor.call_args.args[0]
    assert config["reset_joint_speed"] == pytest.approx(np.deg2rad(10))
    assert config["reset_on_init"] is False
    assert tool.drive.call_args.kwargs["reset"] is False


@pytest.mark.parametrize("option", ["--fps", "--reset-speed"])
@pytest.mark.parametrize("fps", ["0", "-1", "nan", "inf"])
def test_so101_tool_rejects_invalid_control_rates(so101_tool, fps, option):
    run, constructor = so101_tool
    with pytest.raises(SystemExit, match="2"):
        run(option, fps)
    constructor.assert_not_called()


@pytest.mark.parametrize("explicit_port", [False, True])
def test_so101_tool_ignores_unrelated_process_environment(
    monkeypatch, so101_tool, explicit_port
):
    from rlinf.robotics import SO101Config

    monkeypatch.setenv("PORT", "8080")
    monkeypatch.setenv("ID", "unrelated-service-id")
    run, constructor = so101_tool
    run(*(["--port", "/dev/ttyACM1", "--id", "follower"] if explicit_port else []))
    config = constructor.call_args.kwargs["robot_info"].config
    assert config.serial_port == (
        "/dev/ttyACM1" if explicit_port else SO101Config(node_rank=0).serial_port
    )
    assert config.calibration_id == ("follower" if explicit_port else None)


@pytest.mark.parametrize("ports", [None, "/dev/ttyACM0", "/dev/ttyACM0,/dev/ttyACM1"])
def test_so101_tool_rejects_a_port_not_in_the_configured_rig(
    monkeypatch, so101_tool, ports, capsys
):
    monkeypatch.setenv(
        "CALIBRATION_ID",
        "leader,follower" if ports and "," in ports else "leader",
    )
    if ports is not None:
        monkeypatch.setenv("SERIAL_PORT", ports)
    run, constructor = so101_tool
    with pytest.raises(SystemExit) as error:
        run("--port", "/dev/typo")
    assert error.value.code == 2
    assert "No configured SO-101 matches --port" in capsys.readouterr().err
    constructor.assert_not_called()


def test_so101_tool_selects_a_port_with_its_own_calibration(monkeypatch, so101_tool):
    monkeypatch.setenv("SERIAL_PORT", "/dev/ttyACM0,/dev/ttyACM1")
    monkeypatch.setenv("CALIBRATION_ID", "leader,follower")
    monkeypatch.setenv("MAX_RELATIVE_TARGET", "5,12")
    run, constructor = so101_tool
    run("--port", "/dev/ttyACM1")
    config = constructor.call_args.kwargs["robot_info"].config
    assert (config.serial_port, config.calibration_id, config.max_relative_target) == (
        "/dev/ttyACM1",
        "follower",
        12,
    )


def test_so101_tool_requires_selection_with_multiple_arms(monkeypatch, so101_tool):
    monkeypatch.setenv("SERIAL_PORT", "/dev/ttyACM0,/dev/ttyACM1")
    monkeypatch.setenv("CALIBRATION_ID", "leader,follower")
    run, constructor = so101_tool
    with pytest.raises(SystemExit):
        run()
    constructor.assert_not_called()


def test_dummy_franka_requires_an_explicit_camera_layout():
    from rlinf.envs.real.franka import FrankaEnv
    from rlinf.robotics import FrankaConfig, RobotInfo

    with pytest.raises(ValueError, match="including in dummy mode"):
        FrankaEnv({"is_dummy": True})
    info = RobotInfo(
        type="Franka",
        model="Franka",
        config=FrankaConfig(node_rank=0, camera_serials=["dummy"]),
    )
    env = FrankaEnv({"is_dummy": True}, robot_info=info)
    try:
        observation, _ = env.reset()
        assert observation in env.observation_space
        assert list(observation["frames"]) == ["wrist_1"]
        assert env.robot is None
    finally:
        env.close()


def test_dual_franka_hardware_defaults_build_supported_franky_grippers():
    from rlinf.robotics import DualFrankaConfig, DualFrankaRobot
    from rlinf.robotics.parts.end_effectors import EndEffector
    from rlinf.robotics.parts.end_effectors.grippers.franky import FrankyGripper

    config = DualFrankaConfig(node_rank=0)
    assert config.left_gripper_type == config.right_gripper_type == "franka"
    robot = DualFrankaRobot.build(
        left_robot_ip="192.0.2.1",
        right_robot_ip="192.0.2.2",
        left_gripper_type=config.left_gripper_type,
        right_gripper_type=config.right_gripper_type,
    )
    grippers = robot.parts_of_type(EndEffector)
    assert len(grippers) == 2
    assert all(isinstance(gripper, FrankyGripper) for gripper in grippers.values())


def test_scheduler_hardware_passes_plain_nested_settings_to_the_hand(monkeypatch):
    from omegaconf import OmegaConf
    from robot_mocks import mocked_sdks

    from rlinf.robotics import FrankaRobot
    from rlinf.scheduler.hardware import NodeHardwareConfig

    source = OmegaConf.create(
        {
            "type": "Franka",
            "configs": [
                {
                    "node_rank": 0,
                    "end_effector_type": "ruiyan_hand",
                    "end_effector_config": {
                        "port": "/dev/hand",
                        "motor_ids": [1, 2, 3, 4, 5, 6],
                        "default_state": [0.0] * 6,
                    },
                }
            ],
        }
    )
    hardware = NodeHardwareConfig(**source).configs[0]
    settings = hardware.end_effector_config
    assert type(settings) is dict
    assert type(settings["motor_ids"]) is list
    assert type(settings["default_state"]) is list
    with mocked_sdks():
        import rlinf_dexhand.ruiyan as sdk

        driver = Mock()
        monkeypatch.setattr(sdk, "RuiyanHandDriver", driver)
        hand = FrankaRobot.declare_end_effector(
            robot_ip="192.0.2.1",
            node_rank=None,
            name="test-hand",
            end_effector_type=hardware.end_effector_type,
            end_effector_config=settings,
        )
        hand.connect()
        try:
            for name, value in settings.items():
                assert driver.call_args.kwargs[name] == value
            assert type(driver.call_args.kwargs["motor_ids"]) is list
            assert type(driver.call_args.kwargs["default_state"]) is list
        finally:
            hand.disconnect()


MUJOCO_EGL_DEVICE_ID, EGL_DEVICE_ID = EGL_DEVICE_ID_ENV_VARS

_MANAGED_ENV_VARS = ("CUDA_VISIBLE_DEVICES", "MUJOCO_GL", *EGL_DEVICE_ID_ENV_VARS)

# The node from the bug report: nine EGL devices, of which four are GPUs, and an
# EGL enumeration order that does not follow the CUDA one.
_EGL_INDEX_BY_CUDA_ORDINAL = {0: 2, 1: 3, 2: 0, 3: 1}


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in _MANAGED_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    nvidia_gpu._egl_index_by_cuda_device.cache_clear()
    yield
    nvidia_gpu._egl_index_by_cuda_device.cache_clear()


@pytest.fixture(autouse=True)
def _restore_meta_path():
    saved = list(sys.meta_path)
    yield
    sys.meta_path[:] = saved


@pytest.fixture
def egl_devices(monkeypatch):
    """Enumerate the bug report's EGL topology instead of the real driver."""
    monkeypatch.setattr(
        nvidia_gpu,
        "_query_egl_index_by_cuda_ordinal",
        lambda: dict(_EGL_INDEX_BY_CUDA_ORDINAL),
    )


@pytest.fixture
def no_egl(monkeypatch):
    """A node whose driver cannot be asked about EGL devices."""

    def unavailable():
        raise OSError("libEGL.so.1: cannot open shared object file")

    monkeypatch.setattr(nvidia_gpu, "_query_egl_index_by_cuda_ordinal", unavailable)


def _become_a_rendering_worker(monkeypatch, cuda_device_id="3", egl_device_id="1"):
    """Reproduce a worker whose EGL index and CUDA device id disagree."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", cuda_device_id)
    monkeypatch.setenv("MUJOCO_GL", "egl")
    monkeypatch.setenv(MUJOCO_EGL_DEVICE_ID, egl_device_id)


def _accelerator_env_var(monkeypatch, visible_accelerators: list[str]) -> dict:
    monkeypatch.setattr(nvidia_gpu, "_torch_needs_avoid_record_streams", lambda: False)
    return NvidiaGPUManager.get_accelerator_env_var(visible_accelerators)


# ---------------------------------------------------------------------------
# CUDA -> EGL mapping
# ---------------------------------------------------------------------------


def test_every_cuda_device_maps_to_its_own_egl_index(egl_devices):
    resolved = {
        cuda_id: NvidiaGPUManager.get_egl_device_id(cuda_id) for cuda_id in range(4)
    }

    assert resolved == _EGL_INDEX_BY_CUDA_ORDINAL


def test_the_mapping_accepts_the_string_ids_placement_speaks_in(egl_devices):
    assert NvidiaGPUManager.get_egl_device_id("2") == 0


def test_ordinals_are_translated_through_cuda_visible_devices(monkeypatch, egl_devices):
    # EGL_CUDA_DEVICE_NV reports a device's position in CUDA_VISIBLE_DEVICES, so
    # in a process that only sees some GPUs those ordinals are not device ids.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5,6,7")

    assert NvidiaGPUManager.get_egl_device_id(4) == 2
    assert NvidiaGPUManager.get_egl_device_id(7) == 1
    # Devices this process cannot see have no readable mapping.
    assert NvidiaGPUManager.get_egl_device_id(0) is None


def test_an_unmapped_device_has_no_egl_index(egl_devices):
    assert NvidiaGPUManager.get_egl_device_id(8) is None


def test_a_uuid_device_has_no_egl_index(egl_devices):
    assert NvidiaGPUManager.get_egl_device_id("GPU-05d35c06-da01") is None


def test_the_mapping_is_empty_when_the_driver_cannot_be_queried(no_egl):
    assert NvidiaGPUManager.get_egl_device_id(0) is None


def test_the_driver_is_queried_once(monkeypatch):
    calls = []

    def counting_query():
        calls.append(None)
        return dict(_EGL_INDEX_BY_CUDA_ORDINAL)

    monkeypatch.setattr(nvidia_gpu, "_query_egl_index_by_cuda_ordinal", counting_query)

    NvidiaGPUManager.get_egl_device_id(0)
    NvidiaGPUManager.get_egl_device_id(1)

    assert len(calls) == 1


# ---------------------------------------------------------------------------
# Worker env vars
# ---------------------------------------------------------------------------


def test_the_worker_gets_the_egl_index_of_its_own_gpu(monkeypatch, egl_devices):
    monkeypatch.setenv("MUJOCO_GL", "egl")

    env_vars = _accelerator_env_var(monkeypatch, ["3"])

    assert env_vars["CUDA_VISIBLE_DEVICES"] == "3"
    # A CUDA device id is not an EGL index, so it must not be passed through.
    assert env_vars[MUJOCO_EGL_DEVICE_ID] == "1"
    assert env_vars[EGL_DEVICE_ID] == "1"


def test_a_multi_gpu_worker_renders_on_its_first_gpu(monkeypatch, egl_devices):
    monkeypatch.setenv("MUJOCO_GL", "egl")

    env_vars = _accelerator_env_var(monkeypatch, ["2", "3"])

    assert env_vars[MUJOCO_EGL_DEVICE_ID] == "0"


@pytest.mark.parametrize("backend", ["osmesa", "glx"])
def test_cpu_rendering_sets_no_egl_device(monkeypatch, egl_devices, backend):
    monkeypatch.setenv("MUJOCO_GL", backend)

    env_vars = _accelerator_env_var(monkeypatch, ["3"])

    assert not [name for name in EGL_DEVICE_ID_ENV_VARS if name in env_vars]


@pytest.mark.parametrize("backend", ["", "glfw", "OSMesa"])
def test_backends_robosuite_rewrites_to_egl_get_a_device(
    monkeypatch, egl_devices, backend
):
    # robosuite 1.4.1 forces GPU rendering to EGL for every value that is not
    # literally "osmesa" or "glx", down to the casing, so anything else has to
    # be treated as EGL here too.
    monkeypatch.setenv("MUJOCO_GL", backend)

    env_vars = _accelerator_env_var(monkeypatch, ["3"])

    assert env_vars[MUJOCO_EGL_DEVICE_ID] == "1"


def test_a_worker_without_gpus_gets_no_egl_device(monkeypatch, egl_devices):
    monkeypatch.setenv("MUJOCO_GL", "egl")

    env_vars = _accelerator_env_var(monkeypatch, [])

    assert not [name for name in EGL_DEVICE_ID_ENV_VARS if name in env_vars]


def test_an_unmappable_device_falls_back_to_the_cuda_id(monkeypatch, no_egl):
    # The pre-existing behaviour: right whenever the two namespaces happen to
    # agree, which is the common single-node case.
    monkeypatch.setenv("MUJOCO_GL", "egl")

    env_vars = _accelerator_env_var(monkeypatch, ["3"])

    assert env_vars[MUJOCO_EGL_DEVICE_ID] == "3"
    assert env_vars[EGL_DEVICE_ID] == "3"


# ---------------------------------------------------------------------------
# robosuite import shim
# ---------------------------------------------------------------------------


@pytest.fixture
def fake_robosuite(tmp_path, monkeypatch):
    """A stand-in for robosuite that records the environment it was imported with."""
    bindings = tmp_path / "robosuite" / "utils"
    bindings.mkdir(parents=True)
    (tmp_path / "robosuite" / "__init__.py").write_text("")
    (bindings / "__init__.py").write_text("")
    (bindings / "binding_utils.py").write_text(
        textwrap.dedent(
            """
            import os

            SAW_DEVICE_ID = os.environ.get("MUJOCO_EGL_DEVICE_ID", None)
            """
        )
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    yield tmp_path
    for name in [n for n in sys.modules if n.split(".")[0] == "robosuite"]:
        del sys.modules[name]


def test_the_device_is_hidden_from_the_robosuite_import_check(
    monkeypatch, fake_robosuite
):
    # robosuite 1.4.1 asserts MUJOCO_EGL_DEVICE_ID occurs in
    # CUDA_VISIBLE_DEVICES, which a correct EGL index generally does not.
    _become_a_rendering_worker(monkeypatch)
    robosuite_compat.install_robosuite_egl_device_shim()

    bindings = importlib.import_module("robosuite.utils.binding_utils")

    assert bindings.SAW_DEVICE_ID is None
    assert os.environ[MUJOCO_EGL_DEVICE_ID] == "1"


def test_other_modules_import_with_the_device_visible(monkeypatch, fake_robosuite):
    _become_a_rendering_worker(monkeypatch)
    robosuite_compat.install_robosuite_egl_device_shim()

    assert importlib.import_module("robosuite") is not None
    assert os.environ[MUJOCO_EGL_DEVICE_ID] == "1"


def test_a_failed_robosuite_import_still_restores_the_device(
    monkeypatch, fake_robosuite
):
    _become_a_rendering_worker(monkeypatch)
    (fake_robosuite / "robosuite" / "utils" / "binding_utils.py").write_text(
        "raise RuntimeError('import failed')"
    )
    robosuite_compat.install_robosuite_egl_device_shim()

    with pytest.raises(RuntimeError, match="import failed"):
        importlib.import_module("robosuite.utils.binding_utils")

    assert os.environ[MUJOCO_EGL_DEVICE_ID] == "1"


def test_installing_the_shim_repeatedly_leaves_one_finder():
    # Importing rlinf.envs has already installed it once.
    robosuite_compat.install_robosuite_egl_device_shim()
    robosuite_compat.install_robosuite_egl_device_shim()

    finders = [
        finder
        for finder in sys.meta_path
        if isinstance(finder, robosuite_compat._RobosuiteBindingsFinder)
    ]
    assert len(finders) == 1


def test_importing_the_env_package_installs_the_shim():
    # Simulator subprocesses re-import rlinf.envs in a fresh interpreter and rely
    # on it to install the shim before any simulator is imported.
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent(
                """
                import sys

                import rlinf.envs  # noqa: F401
                from rlinf.utils.robosuite_compat import _RobosuiteBindingsFinder

                assert any(
                    isinstance(f, _RobosuiteBindingsFinder) for f in sys.meta_path
                )
                assert "rlinf.scheduler" not in sys.modules, (
                    "the env package must not drag the scheduler into every "
                    "simulator subprocess"
                )
                """
            ),
        ],
        capture_output=True,
        text=True,
    )

    assert child.returncode == 0, child.stderr


@pytest.mark.skipif(
    importlib.util.find_spec("robosuite") is None, reason="robosuite is not installed"
)
def test_real_robosuite_imports_with_a_mismatched_egl_index():
    # The EGL index and the CUDA ordinal disagree here, which is what robosuite
    # 1.4.1 refuses to import with.
    env = os.environ.copy()
    env.update(
        {"CUDA_VISIBLE_DEVICES": "3", "MUJOCO_GL": "osmesa", MUJOCO_EGL_DEVICE_ID: "1"}
    )
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent(
                """
                import os

                import rlinf.envs  # installs the shim
                import robosuite.utils.binding_utils  # noqa: F401

                assert os.environ["MUJOCO_EGL_DEVICE_ID"] == "1"
                """
            ),
        ],
        capture_output=True,
        text=True,
        env=env,
    )

    assert child.returncode == 0, child.stderr


# ---------------------------------------------------------------------------
# HIP -> render device (AMD: DRI_PRIME for Vulkan, device index for EGL)
# ---------------------------------------------------------------------------

# An 8x W7900D node: KFD nodes 0-1 are the CPU sockets, 2-9 the GPUs in PCI bus
# order (gfx_target_version 110000 = gfx1100).
_W7900D_GPU_BUSES = [0x03, 0x23, 0x43, 0x63, 0x83, 0xA3, 0xC3, 0xE3]


@pytest.fixture
def kfd_topology(tmp_path, monkeypatch):
    """Build a fake KFD topology and /dev/dri, and point amd_gpu at them."""
    nodes = tmp_path / "nodes"
    dri = tmp_path / "dri"
    nodes.mkdir()
    dri.mkdir()

    def make(gpu_buses, gfx_target=110000, openable=None):
        for node_id in range(2):
            (nodes / str(node_id)).mkdir()
            (nodes / str(node_id) / "properties").write_text(
                "cpu_cores_count 64\ngfx_target_version 0\nlocation_id 0\n"
            )
        for index, bus in enumerate(gpu_buses):
            node = nodes / str(2 + index)
            node.mkdir()
            node.joinpath("properties").write_text(
                f"gfx_target_version {gfx_target}\n"
                f"location_id {bus << 8}\n"
                "domain 0\n"
                f"drm_render_minor {128 + index}\n"
            )
            if openable is None or index in openable:
                (dri / f"renderD{128 + index}").write_text("")

    def egl_lists(render_minors):
        """Make EGL enumerate the GPUs with these render minors, in this order."""
        monkeypatch.setattr(
            amd_gpu,
            "_query_egl_index_by_render_node",
            lambda: {
                str(dri / f"renderD{minor}"): egl_index
                for egl_index, minor in enumerate(render_minors)
            },
        )

    make.egl_lists = egl_lists

    monkeypatch.setattr(amd_gpu, "_KFD_TOPOLOGY_NODES", str(nodes))
    monkeypatch.setattr(amd_gpu, "_DRI_DEVICE_DIR", str(dri))
    monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("MUJOCO_GL", raising=False)
    # No EGL devices unless a test asks for them; never the host's.
    egl_lists([])
    amd_gpu._rdna_gpus_by_hip_device.cache_clear()
    amd_gpu._egl_index_by_hip_device.cache_clear()
    yield make
    amd_gpu._rdna_gpus_by_hip_device.cache_clear()
    amd_gpu._egl_index_by_hip_device.cache_clear()


def test_every_hip_device_renders_on_its_own_pci_slot(kfd_topology):
    kfd_topology(_W7900D_GPU_BUSES)

    resolved = [AMDGPUManager.get_dri_prime(hip_id) for hip_id in range(8)]

    assert resolved == [f"pci-0000_{bus:02x}_00_0" for bus in _W7900D_GPU_BUSES]


def test_the_dri_prime_mapping_accepts_string_ids(kfd_topology):
    kfd_topology(_W7900D_GPU_BUSES)

    assert AMDGPUManager.get_dri_prime("5") == "pci-0000_a3_00_0"


def test_unknown_and_uuid_devices_have_no_dri_prime(kfd_topology):
    kfd_topology(_W7900D_GPU_BUSES)

    assert AMDGPUManager.get_dri_prime(8) is None
    assert AMDGPUManager.get_dri_prime("GPU-05d35c06-da01") is None


def test_gpus_this_process_cannot_open_are_not_numbered(kfd_topology):
    # A container given renderD130 and renderD133 only: ROCr numbers just
    # those two, so HIP ids 0 and 1 are buses 0x43 and 0xa3.
    kfd_topology(_W7900D_GPU_BUSES[:6], openable={2, 5})

    assert AMDGPUManager.get_dri_prime(0) == "pci-0000_43_00_0"
    assert AMDGPUManager.get_dri_prime(1) == "pci-0000_a3_00_0"
    assert AMDGPUManager.get_dri_prime(2) is None


def test_rocr_visible_devices_applies_before_hip_numbering(kfd_topology, monkeypatch):
    kfd_topology(_W7900D_GPU_BUSES)
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "6,7")

    assert AMDGPUManager.get_dri_prime(0) == "pci-0000_c3_00_0"
    assert AMDGPUManager.get_dri_prime(1) == "pci-0000_e3_00_0"


@pytest.mark.parametrize("rocr_visible", ["-1", "6,-1"])
def test_a_negative_rocr_visible_index_pins_no_gpu(
    kfd_topology, monkeypatch, rocr_visible
):
    # ROCr exposes no GPU for an out-of-range index, so none may be pinned; the
    # last GPU must not be picked as Python's gpus[-1] would.
    kfd_topology(_W7900D_GPU_BUSES)
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", rocr_visible)

    assert AMDGPUManager.get_dri_prime(0) is None


def test_cdna_gpus_are_not_pinned(kfd_topology):
    kfd_topology([0x0C, 0x22], gfx_target=90402)  # gfx942

    assert AMDGPUManager.get_dri_prime(0) is None
    assert AMDGPUManager.get_worker_local_env_var([0]) == {}


def test_a_node_without_kfd_gets_no_dri_prime(kfd_topology, monkeypatch, tmp_path):
    monkeypatch.setattr(amd_gpu, "_KFD_TOPOLOGY_NODES", str(tmp_path / "missing"))

    assert AMDGPUManager.get_worker_local_env_var([3]) == {}


def test_a_worker_renders_on_its_first_gpu(kfd_topology):
    kfd_topology(_W7900D_GPU_BUSES)

    env_vars = AMDGPUManager.get_worker_local_env_var([5, 6])

    assert env_vars == {DRI_PRIME_ENV: "pci-0000_a3_00_0"}


def test_the_driver_leaves_the_render_device_to_the_worker(kfd_topology):
    # The driver may run on a node with another PCI layout, so the env vars it
    # builds for a worker carry the GPUs but not the render device.
    kfd_topology(_W7900D_GPU_BUSES)

    env_vars = AMDGPUManager.get_accelerator_env_var(["5", "6"])

    assert env_vars["HIP_VISIBLE_DEVICES"] == "5,6"
    assert DRI_PRIME_ENV not in env_vars


def test_only_amd_workers_resolve_a_render_device(kfd_topology):
    kfd_topology(_W7900D_GPU_BUSES)

    amd = AcceleratorUtil.get_worker_local_env_var(AcceleratorType.AMD_GPU, [5])
    nvidia = AcceleratorUtil.get_worker_local_env_var(AcceleratorType.NV_GPU, [5])

    assert amd == {DRI_PRIME_ENV: "pci-0000_a3_00_0"}
    assert nvidia == {}


def test_a_worker_without_gpus_gets_no_dri_prime(kfd_topology):
    kfd_topology(_W7900D_GPU_BUSES)

    assert AMDGPUManager.get_worker_local_env_var([]) == {}


def test_the_kfd_topology_is_read_once(kfd_topology, monkeypatch):
    kfd_topology(_W7900D_GPU_BUSES)
    reads = []
    original = amd_gpu._read_kfd_node_properties

    def counting_read(node_dir):
        reads.append(node_dir)
        return original(node_dir)

    monkeypatch.setattr(amd_gpu, "_read_kfd_node_properties", counting_read)

    AMDGPUManager.get_dri_prime(0)
    AMDGPUManager.get_dri_prime(1)
    AMDGPUManager.get_egl_device_id(0)
    AMDGPUManager.get_worker_local_env_var([1])

    assert len(reads) == 10


def test_a_worker_renders_egl_on_its_own_gpu(kfd_topology):
    # Mesa lists the two GPUs in the reverse of the HIP order: HIP 0 is EGL 1
    # and HIP 1 is EGL 0.
    kfd_topology([0x46, 0x23], gfx_target=120001)
    kfd_topology.egl_lists([129, 128])

    assert AMDGPUManager.get_egl_device_id(0) == 1
    assert AMDGPUManager.get_egl_device_id("1") == 0
    assert AMDGPUManager.get_worker_local_env_var([1, 0]) == {
        DRI_PRIME_ENV: "pci-0000_23_00_0",
        MUJOCO_EGL_DEVICE_ID: "0",
        EGL_DEVICE_ID: "0",
    }


@pytest.mark.parametrize("backend", ["osmesa", "glx"])
def test_cpu_rendering_gets_no_egl_device(kfd_topology, monkeypatch, backend):
    kfd_topology(_W7900D_GPU_BUSES)
    kfd_topology.egl_lists(range(128, 136))
    monkeypatch.setenv("MUJOCO_GL", backend)

    env_vars = AMDGPUManager.get_worker_local_env_var([5])

    assert env_vars == {DRI_PRIME_ENV: "pci-0000_a3_00_0"}


def test_a_gpu_egl_does_not_list_gets_no_egl_device(kfd_topology):
    # Mesa too old for the GPU enumerates only its software device.
    kfd_topology(_W7900D_GPU_BUSES)
    kfd_topology.egl_lists([])

    assert AMDGPUManager.get_egl_device_id(0) is None
    assert AMDGPUManager.get_worker_local_env_var([0]) == {
        DRI_PRIME_ENV: "pci-0000_03_00_0"
    }


def test_a_node_without_egl_gets_no_egl_device(kfd_topology, monkeypatch):
    kfd_topology(_W7900D_GPU_BUSES)

    def no_egl():
        raise OSError("libEGL.so.1: cannot open shared object file")

    monkeypatch.setattr(amd_gpu, "_query_egl_index_by_render_node", no_egl)

    assert AMDGPUManager.get_egl_device_id(0) is None


def test_cdna_gpus_get_no_egl_device(kfd_topology):
    kfd_topology([0x0C, 0x22], gfx_target=90402)  # gfx942
    kfd_topology.egl_lists([128, 129])

    assert AMDGPUManager.get_egl_device_id(0) is None


class _FakeCudaTensor:
    def torch(self):
        return torch.tensor([1.0])


class _FakePx:
    def __init__(self):
        self.cuda_articulation_link_data = _FakeCudaTensor()
        self.cuda_articulation_qacc = _FakeCudaTensor()
        self.cuda_articulation_qf = _FakeCudaTensor()
        self.cuda_articulation_qpos = _FakeCudaTensor()
        self.cuda_articulation_qvel = _FakeCudaTensor()
        self.cuda_articulation_target_qpos = _FakeCudaTensor()
        self.cuda_articulation_target_qvel = _FakeCudaTensor()
        self.cuda_rigid_body_data = _FakeCudaTensor()
        self.cuda_rigid_dynamic_data = _FakeCudaTensor()

    def gpu_update_articulation_kinematics(self):
        return None


class _FakeScene:
    def __init__(self):
        self.px = _FakePx()
        self.timestep = None

    def get_timestep(self):
        return 0.02

    def set_timestep(self, timestep):
        self.timestep = timestep

    def _gpu_apply_all(self):
        return None

    def _gpu_fetch_all(self):
        return None


class _FakeBatchedRng:
    rngs = ["rng"]


class _FakeController:
    def __init__(self):
        self.loaded_state = None

    def get_state(self):
        return {"controller": torch.tensor([1.0])}

    def set_state(self, state):
        self.loaded_state = state


class _FakeAgent:
    def __init__(self):
        self.controller = _FakeController()


class _FakeEnv:
    def __init__(self):
        self.unwrapped = self
        self.device = "cpu"
        self.scene = _FakeScene()
        self._main_rng = "main_rng"
        self._batched_main_rng = _FakeBatchedRng()
        self._main_seed = 123
        self._episode_rng = "episode_rng"
        self._batched_episode_rng = _FakeBatchedRng()
        self._episode_seed = 456
        self.action_space = "action_space"
        self.single_action_space = "single_action_space"
        self._orig_single_action_space = "orig_single_action_space"
        self._elapsed_steps = torch.tensor([3])
        self._init_raw_obs = {"obs": torch.tensor([1.0])}
        self.agent = _FakeAgent()
        self.task_reset_states = {}
        self.task_metric_states = {}
        self.reset_seed = None
        self.reset_options = None
        self.loaded_state = None

    def get_state(self):
        return {"sim": torch.tensor([2.0])}

    def reset(self, seed=None, options=None):
        self.reset_seed = seed
        self.reset_options = options

    def set_state(self, state):
        self.loaded_state = state


@pytest.fixture
def maniskill_env_class(monkeypatch):
    # Load the wrapper without importing the SDK-backed task registry.
    package = "rlinf.envs.sim.maniskill"
    package_dir = Path(__file__).resolve().parents[2] / "rlinf/envs/sim/maniskill"
    fake_package = types.ModuleType(package)
    fake_package.__path__ = [str(package_dir)]
    monkeypatch.setitem(sys.modules, package, fake_package)
    sdk_modules = {
        "mani_skill.envs.sapien_env": SimpleNamespace(BaseEnv=object),
        "mani_skill.utils": SimpleNamespace(common=None, gym_utils=None),
        "mani_skill.utils.common": SimpleNamespace(torch_clone_dict=dict),
        "mani_skill.utils.structs.types": SimpleNamespace(Array=torch.Tensor),
        "mani_skill.utils.visualization.misc": SimpleNamespace(
            put_info_on_image=None, tile_images=None
        ),
    }
    for name, module in sdk_modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    spec = importlib.util.spec_from_file_location(
        f"{package}.maniskill_env", package_dir / "maniskill_env.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ManiskillEnv


@pytest.fixture
def maniskill_reset_env(maniskill_env_class):
    class Simulator:
        device = "cpu"
        num_envs = 2
        obs_mode = "state"

        def __init__(self):
            self.unwrapped = self

        def reset(self, *, seed, options):
            self.seed = seed
            self.options = options
            return torch.zeros(self.num_envs, 1), {}

    env = object.__new__(maniskill_env_class)
    env.env = Simulator()
    env.cfg = OmegaConf.create(
        {"wrap_obs_mode": "simple", "_reconfigure_on_full_reset": True}
    )
    env.seed = 10
    env.use_fixed_reset_state_ids = True
    env.reset_state_ids = torch.tensor([4, 7])
    env.prev_step_reward = torch.ones(2)
    env.record_metrics = True
    env._init_metrics()
    env.success_once[:] = True
    return env


def test_maniskill_fixed_eval_reset_preserves_explicit_options(maniskill_reset_env):
    env = maniskill_reset_env
    env.reset()
    assert env.env.seed == 10
    assert env.env.options["reconfigure"] is True
    assert torch.equal(env.env.options["episode_id"], env.reset_state_ids)
    assert not env.success_once.any()

    explicit = {"episode_id": [8, 9], "reconfigure": False, "custom": "value"}
    env.reset(seed=[31, 32], options=explicit)
    assert env.env.seed == [31, 32]
    assert env.env.options == explicit
    assert env.env.options is not explicit

    no_override = {"custom": "value"}
    env.reset(seed=0, options=no_override)
    assert env.env.seed == 0
    assert env.env.options["reconfigure"] is True
    assert torch.equal(env.env.options["episode_id"], env.reset_state_ids)
    assert no_override == {"custom": "value"}


def test_maniskill_partial_auto_reset_uses_selected_fixed_ids(maniskill_reset_env):
    env = maniskill_reset_env
    dones = torch.tensor([False, True])
    _, infos = env._handle_auto_reset(dones, {}, {"success": dones})

    assert env.env.seed is None
    assert set(env.env.options) == {"env_idx", "episode_id"}
    assert env.env.options["env_idx"].tolist() == [1]
    assert env.env.options["episode_id"].tolist() == [7]
    assert env.success_once.tolist() == [True, False]
    assert torch.equal(infos["_final_info"], dones)

    options = {"env_idx": torch.tensor([0]), "custom": "value"}
    env.reset(seed=0, options=options)
    assert env.env.seed == 0
    assert env.env.options == options


@pytest.mark.parametrize("fixed_ids", [False, True])
def test_maniskill_training_reset_keeps_reconfigure_default(
    maniskill_reset_env, fixed_ids
):
    env = maniskill_reset_env
    del env.cfg._reconfigure_on_full_reset
    env.use_fixed_reset_state_ids = fixed_ids
    env.reset()
    assert "reconfigure" not in env.env.options
    assert ("episode_id" in env.env.options) is fixed_ids


def _load_maniskill_env_module(monkeypatch):
    package = "rlinf.envs.sim.maniskill"
    package_dir = Path(__file__).resolve().parents[2] / "rlinf/envs/sim/maniskill"
    fake_package = types.ModuleType(package)
    fake_package.__path__ = [str(package_dir)]
    monkeypatch.setitem(sys.modules, package, fake_package)
    sdk_modules = {
        "mani_skill.envs.sapien_env": SimpleNamespace(BaseEnv=object),
        "mani_skill.utils": SimpleNamespace(common=None, gym_utils=None),
        "mani_skill.utils.common": SimpleNamespace(torch_clone_dict=dict),
        "mani_skill.utils.structs.types": SimpleNamespace(Array=torch.Tensor),
        "mani_skill.utils.visualization.misc": SimpleNamespace(
            put_info_on_image=None, tile_images=None
        ),
    }
    for name, module in sdk_modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.delitem(sys.modules, f"{package}.maniskill_env", raising=False)

    spec = importlib.util.spec_from_file_location(
        f"{package}.maniskill_env", package_dir / "maniskill_env.py"
    )
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def _make_maniskill_state_env(module):
    env = object.__new__(module.ManiskillEnv)
    env.env = _FakeEnv()
    env.seed = 10
    env.prev_step_reward = torch.tensor([0.5])
    env.reset_state_ids = torch.tensor([1])
    env._generator = torch.Generator()
    env._generator.manual_seed(0)
    env._is_start = True
    env.record_metrics = False
    return env


def test_maniskill_state_returns_none_before_reset_and_excludes_video_counter(
    monkeypatch,
):
    module = _load_maniskill_env_module(monkeypatch)
    env = _make_maniskill_state_env(module)
    orig_reset_tensor = torch.tensor([1.0, 2.0])
    env.env.task_reset_states = {"obj_pose": orig_reset_tensor}

    state_buffer = env.get_state()
    assert state_buffer is not None
    state = torch.load(io.BytesIO(state_buffer), map_location="cpu", weights_only=False)
    assert "video_cnt" not in state
    # get_state() must not mutate self.env.task_reset_states in place.
    assert env.env.task_reset_states["obj_pose"] is orig_reset_tensor

    env.env._init_raw_obs = None
    assert env.get_state() is None


def test_maniskill_load_state_accepts_state_without_video_counter(
    monkeypatch,
):
    module = _load_maniskill_env_module(monkeypatch)
    monkeypatch.setattr(
        module, "set_batch_rng_state", lambda rng_state: _FakeBatchedRng()
    )
    env = _make_maniskill_state_env(module)

    source_state = torch.load(
        io.BytesIO(env.get_state()),
        map_location="cpu",
        weights_only=False,
    )
    assert "video_cnt" not in source_state

    env.load_state(_serialize_state(source_state))

    assert env.env.reset_seed == env.seed
    assert env.env.reset_options == {"reconfigure": False}
    torch.testing.assert_close(env.env.loaded_state["sim"], torch.tensor([2.0]))
    assert env.env.scene.timestep == 0.02
    assert not hasattr(env, "video_cnt")


def test_maniskill_load_state_ignores_legacy_video_counter(monkeypatch):
    module = _load_maniskill_env_module(monkeypatch)
    monkeypatch.setattr(
        module, "set_batch_rng_state", lambda rng_state: _FakeBatchedRng()
    )
    env = _make_maniskill_state_env(module)

    source_state = torch.load(
        io.BytesIO(env.get_state()),
        map_location="cpu",
        weights_only=False,
    )
    source_state["video_cnt"] = 7

    env.load_state(_serialize_state(source_state))

    assert not hasattr(env, "video_cnt")


def _serialize_state(state):
    buffer = io.BytesIO()
    torch.save(state, buffer)
    return buffer.getvalue()


def test_net_emulation_config_parses_legacy_crossdc_pairs():
    cfg = OmegaConf.create(
        {
            "enabled": True,
            "symmetric": True,
            "crossdc_pairs": [
                {"src": "Env:0", "dst": "Actor:0", "delay_ms": 10},
            ],
            "bandwidth_groups": [],
        }
    )

    net_cfg = NetEmulationConfig.from_cfg(cfg)

    assert net_cfg is not None
    assert net_cfg.crossdc_pairs == (
        CrossDCPair(src="Env:0", dst="Actor:0", delay_ms=10.0),
    )


def test_net_emulation_config_endpoint_ranges_equal_explicit_lists():
    def build_cfg(src, dst, members):
        return OmegaConf.create(
            {
                "enabled": True,
                "symmetric": True,
                "crossdc_pairs": [
                    {"src": src, "dst": dst, "delay_ms": 10},
                ],
                "bandwidth_groups": [
                    {"members": members, "bandwidth_mbps": 1000},
                ],
            }
        )

    explicit_cfg = build_cfg(
        ["Env:0", "Env:1"],
        ["Actor:0", "Actor:1"],
        ["Env:0", "Env:1", "Actor:0", "Actor:1"],
    )
    range_cfg = build_cfg(["Env:0-1"], ["Actor:0-1"], ["Env:0-1", "Actor:0-1"])

    assert NetEmulationConfig.from_cfg(range_cfg) == NetEmulationConfig.from_cfg(
        explicit_cfg
    )


@pytest.mark.parametrize("field_name", ["src", "dst"])
def test_net_emulation_config_rejects_empty_crossdc_pair_endpoint_lists(field_name):
    cfg = OmegaConf.create(
        {
            "enabled": True,
            "symmetric": True,
            "crossdc_pairs": [
                {
                    "src": ["Env:0"],
                    "dst": ["Actor:0"],
                    "delay_ms": 10,
                },
            ],
            "bandwidth_groups": [],
        }
    )
    cfg.crossdc_pairs[0][field_name] = []

    with pytest.raises(ValueError, match=field_name):
        NetEmulationConfig.from_cfg(cfg)


def test_net_emulation_config_disabled_returns_none():
    cfg = OmegaConf.create({"enabled": False, "crossdc_pairs": []})

    assert NetEmulationConfig.from_cfg(cfg) is None
    assert NetEmulationConfig.from_cfg(None) is None


def _manager(**overrides):
    """Build a NetEmulationManager directly, bypassing the Ray actor launch."""
    cfg = {
        "enabled": True,
        "symmetric": True,
        "crossdc_pairs": [
            {"src": "EnvGroup:0", "dst": "ActorGroup:0", "delay_ms": 100}
        ],
        "bandwidth_groups": [],
    }
    cfg.update(overrides)
    return NetEmulationManager(cfg)


def test_reserve_returns_zero_for_unemulated_links():
    manager = _manager()

    assert manager.reserve("EnvGroup:0", "RolloutGroup:0", 1024) == 0.0


def test_reserve_applies_link_delay_in_both_directions():
    manager = _manager()

    assert manager.reserve("EnvGroup:0", "ActorGroup:0", 0) == pytest.approx(
        0.1, abs=0.02
    )
    # symmetric: true mirrors every configured pair.
    assert manager.reserve("ActorGroup:0", "EnvGroup:0", 0) == pytest.approx(
        0.1, abs=0.02
    )


def test_reserve_ignores_group_suffix_in_endpoint_names():
    """Endpoints may be written with or without the trailing ``Group``."""
    manager = _manager(
        crossdc_pairs=[{"src": "Env:0", "dst": "Actor:0", "delay_ms": 100}]
    )

    assert manager.reserve("EnvGroup:0", "ActorGroup:0", 0) == pytest.approx(
        0.1, abs=0.02
    )


def test_reserve_charges_transfer_time_against_the_bandwidth_budget():
    # 8 Mbps == 1 MB/s, so a 1 MB payload occupies the link for one second.
    manager = _manager(
        bandwidth_groups=[
            {"members": ["EnvGroup:0"], "bandwidth_mbps": 8},
            {"members": ["ActorGroup:0"], "bandwidth_mbps": 8},
        ]
    )

    one_mb = 1_000_000
    assert manager.reserve("EnvGroup:0", "ActorGroup:0", one_mb) == pytest.approx(
        1.1, abs=0.02
    )
    # The uplink is still busy, so a second send queues behind the first.
    assert manager.reserve("EnvGroup:0", "ActorGroup:0", one_mb) == pytest.approx(
        2.1, abs=0.02
    )


def test_estimate_payload_size_counts_tensor_storage():
    tensor = torch.zeros(256, dtype=torch.float32)  # 1024 bytes of data

    assert NetEmulationManager.estimate_payload_size_bytes(tensor) == 1024
    assert NetEmulationManager.estimate_payload_size_bytes(None) == 0


def test_estimate_payload_size_walks_nested_containers():
    payload = {"a": torch.zeros(256, dtype=torch.float32), "b": [torch.zeros(256)]}

    size = NetEmulationManager.estimate_payload_size_bytes(payload)

    # Two tensors of 1024 bytes each, plus per-tensor overhead and pickled keys.
    assert size > 2048
    assert size < 2048 + 4 * 256


def test_estimate_payload_size_falls_back_to_pickle_for_plain_objects():
    payload = {"task": "pick up the cube", "step": 7}

    size = NetEmulationManager.estimate_payload_size_bytes(payload)

    assert size == len(pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))


def test_reserve_broadcast_charges_the_uplink_once():
    # 8 Mbps == 1 MB/s on each side.
    manager = _manager(
        crossdc_pairs=[
            {"src": "Env:0", "dst": ["Actor:0", "Actor:1"], "delay_ms": 100}
        ],
        bandwidth_groups=[
            {"members": ["Env:0"], "bandwidth_mbps": 8},
            {"members": ["Actor:0", "Actor:1"], "bandwidth_mbps": 8},
        ],
    )

    one_mb = 1_000_000
    # Both receivers share one bandwidth group, so the payload crosses the link
    # once: 1s uplink + 0.1s delay, not 2s.
    assert manager.reserve_broadcast(
        "EnvGroup:0", ["ActorGroup:0", "ActorGroup:1"], one_mb
    ) == pytest.approx(1.1, abs=0.02)


def test_reserve_broadcast_waits_for_the_slowest_destination():
    manager = _manager(
        crossdc_pairs=[
            {"src": "Env:0", "dst": "Actor:0", "delay_ms": 50},
            {"src": "Env:0", "dst": "Actor:1", "delay_ms": 200},
        ],
    )

    assert manager.reserve_broadcast(
        "EnvGroup:0", ["ActorGroup:0", "ActorGroup:1"], 0
    ) == pytest.approx(0.2, abs=0.02)


def test_reserve_broadcast_ignores_unemulated_destinations():
    manager = _manager()

    assert (
        manager.reserve_broadcast("EnvGroup:0", ["RolloutGroup:0", "EnvGroup:1"], 4096)
        == 0.0
    )


def _first_eval_seeds(
    *,
    seed_count: int,
    total_num_envs: int,
    total_num_processes: int,
    group_size: int = 1,
    base_seed: int = 0,
) -> list[int]:
    success_seeds = torch.arange(seed_count, dtype=torch.long)
    selected_seeds = []
    for seed_offset in range(total_num_processes):
        num_envs = total_num_envs // total_num_processes
        num_group = num_envs // group_size
        worker_seeds = partition_success_seeds(
            success_seeds,
            base_seed=base_seed,
            seed_offset=seed_offset,
            total_num_processes=total_num_processes,
            num_group=num_group,
        )
        selected_seeds.extend(worker_seeds[:num_group].tolist())
    return selected_seeds


@pytest.mark.parametrize(
    ("seed_count", "total_num_envs", "total_num_processes"),
    [
        (320, 128, 4),
        (320, 128, 8),
        (320, 128, 16),
        (260, 128, 4),
        (200, 128, 8),
        (150, 128, 4),
    ],
)
def test_robotwin_eval_success_seeds_do_not_overlap_across_workers(
    seed_count: int,
    total_num_envs: int,
    total_num_processes: int,
):
    """Regression test for duplicate RoboTwin eval seeds across EnvWorkers."""
    selected_seeds = _first_eval_seeds(
        seed_count=seed_count,
        total_num_envs=total_num_envs,
        total_num_processes=total_num_processes,
    )

    assert len(selected_seeds) == total_num_envs
    assert len(set(selected_seeds)) == total_num_envs


def test_robotwin_eval_success_seed_order_is_controlled_by_base_seed():
    selected_seed_0 = _first_eval_seeds(
        seed_count=320,
        total_num_envs=128,
        total_num_processes=4,
        base_seed=0,
    )
    selected_seed_0_again = _first_eval_seeds(
        seed_count=320,
        total_num_envs=128,
        total_num_processes=4,
        base_seed=0,
    )
    selected_seed_1 = _first_eval_seeds(
        seed_count=320,
        total_num_envs=128,
        total_num_processes=4,
        base_seed=1,
    )

    assert selected_seed_0 == selected_seed_0_again
    assert selected_seed_0 != selected_seed_1


def _wait_until(predicate: Any, timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return bool(predicate())


def test_r2_reach_env_dummy_and_faked_sdk():
    """R2ReachEnv supports dummy mode, single/dual arms, hands, mobile base, and faked RFrame SDK."""
    from robot_mocks import mocked_sdks

    from rlinf.envs.real.r2 import R2ReachEnv
    from rlinf.robotics import R2Config

    # 1. Dummy mode (no hardware or SDK connection)
    dummy_env = R2ReachEnv(
        override_cfg={
            "is_dummy": True,
            "enable_camera_player": False,
            "step_frequency": 10000.0,
        },
        worker_info=None,
        robot_info=_robot_info(
            R2Config(node_rank=0, enable_base=True, cameras=["head", "wrist_left"])
        ),
        env_idx=0,
    )
    try:
        # 2*(7 arm + 1 gripper) + 3 base = 19
        assert dummy_env.action_space.shape == (19,)
        assert dummy_env.robot is None
        _assert_legacy_transition(dummy_env)
    finally:
        dummy_env.close()

    # 2. Faked RFrame SDK (in-process connection when worker_info is None)
    with mocked_sdks() as made:
        controller = made["rframe"].controller
        cfg = R2Config()
        assert cfg.node_rank is None
        assert cfg.enable_base is True
        assert cfg.cameras == ["head", "wrist_left", "wrist_right"]
        env = R2ReachEnv(
            override_cfg={
                "is_dummy": False,
                "enable_camera_player": False,
                "step_frequency": 10000.0,
                "use_dense_reward": True,
                "enable_random_reset": True,
                "max_num_steps": 3,
            },
            worker_info=None,
            robot_info=_robot_info(cfg),
            env_idx=0,
        )
        try:
            assert env.robot.owners()[0].node_rank is None
            obs, _ = env.reset(seed=42)
            assert env.observation_space.contains(obs)
            assert obs["state"]["arm_joint_position"].shape == (14,)
            assert obs["state"]["tcp_pose"].shape == (12,)
            assert obs["state"]["gripper_position"].shape == (2,)
            assert obs["state"]["base_pose"].shape == (3,)
            assert set(obs["frames"]) == {"head", "wrist_left", "wrist_right"}

            target_action = np.zeros(env.action_space.shape, dtype=np.float32)
            obs, reward, terminated, truncated, _ = env.step(target_action)
            assert env.observation_space.contains(obs)
            assert np.isfinite(reward)
            assert not truncated
        finally:
            env.close()

        # 3. Auto-detecting 20-DoF + 6-DoF dexterous hands when R2Config leaves them unset
        controller.configure(body_dof=20, end_effector_type="hand")
        try:
            auto_cfg = R2Config(node_rank=0, enable_base=False, cameras=[])
            hand_env = R2ReachEnv(
                override_cfg={
                    "is_dummy": False,
                    "enable_camera_player": False,
                    "step_frequency": 10000.0,
                },
                worker_info=None,
                robot_info=_robot_info(auto_cfg),
                env_idx=0,
            )
            try:
                assert hand_env.hardware.body_dof == 20
                assert hand_env.hardware.end_effector_type == "hand"
                # 2 * (7 arm + 6 hand) = 26
                assert hand_env.action_space.shape == (26,)
                obs, _ = hand_env.reset(seed=7)
                assert hand_env.observation_space.contains(obs)
                assert obs["state"]["gripper_position"].shape == (12,)
            finally:
                hand_env.close()
        finally:
            controller.configure()

        # 4. Fault recovery during step() truncates episode when truncate_on_fault_recovery=True
        fault_cfg = R2Config(
            node_rank=0,
            cameras=[],
            enable_fault_recovery=True,
        )
        fault_env = R2ReachEnv(
            override_cfg={
                "is_dummy": False,
                "enable_camera_player": False,
                "step_frequency": 10000.0,
                "max_num_steps": 50,
                "truncate_on_fault_recovery": True,
            },
            worker_info=None,
            robot_info=_robot_info(fault_cfg),
            env_idx=0,
        )
        try:
            fault_env.reset(seed=11)
            conn = fault_env.robot.owners()[0]
            controller.report_health("M.ARM-E-501")

            action = np.full(fault_env.action_space.shape, 0.15, dtype=np.float32)
            obs, _reward, terminated, truncated, info = fault_env.step(action)
            assert fault_env.observation_space.contains(obs)
            assert not terminated
            assert truncated is True
            assert info.get("fault_truncated") is True
            assert info["robot_fault"]["level"] == "recoverable_fault"
            assert "M.ARM-E-501" in info["robot_fault"]["error_message"]
            assert fault_env.robot.diagnose().healthy is True

            # Subsequent step after recovery runs normally without truncation
            obs2, _, _, truncated2, info2 = fault_env.step(action)
            assert truncated2 is False
            assert "robot_fault" not in info2

            # When truncate_on_fault_recovery=False, recovery still reports info["robot_fault"] without truncating
            fault_env.config.truncate_on_fault_recovery = False
            conn._recovery_timestamps.clear()
            controller.report_health(
                "C.MC-E-804", message="GENERAL_ERROR(MOTION,COLLISION_DETECTED,robot)"
            )
            _, _, _, truncated3, info3 = fault_env.step(action)
            assert truncated3 is False
            assert "fault_truncated" not in info3
            assert info3["robot_fault"]["error_code"] == 304
        finally:
            fault_env.close()

        # 5. Dual-arm PICO VR teleoperation via build_stack on R2ReachEnv
        from robot_mocks.teleop import pico_packet

        from rlinf.envs.real.wrappers import build_stack
        from rlinf.robotics.parts.arms.r2 import (
            R2_LEFT_READY_QPOS,
            R2_RIGHT_READY_QPOS,
        )
        from rlinf.robotics.parts.transports import pico as pico_transport

        teleop_addr = "tcp://x:1"
        teleop_cfg = {
            "no_gripper": False,
            "pico": {"zmq_addr": teleop_addr},
            "teleop": [
                {"pico": {"drives": "left"}},
                {"pico": {"drives": "right"}},
            ],
        }
        raw_r2 = R2ReachEnv(
            override_cfg={
                "is_dummy": False,
                "enable_camera_player": False,
                "step_frequency": 10000.0,
                "reset_joint_qpos": tuple(
                    float(x)
                    for x in np.concatenate([R2_LEFT_READY_QPOS, R2_RIGHT_READY_QPOS])
                ),
            },
            worker_info=None,
            robot_info=_robot_info(R2Config(node_rank=0, cameras=[])),
            env_idx=0,
        )
        wrapped_r2 = build_stack(raw_r2, teleop_cfg)
        try:
            obs, _ = wrapped_r2.reset(seed=5)
            zmq = pico_transport.zmq

            def _pub_until(packet: dict, check):
                devices = [entry.device for entry in wrapped_r2.device.group.entries]
                zmq.frame = packet
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline:
                    readings = [d.get_observation() for d in devices]
                    if check(readings):
                        return
                    time.sleep(0.002)
                raise AssertionError(f"Timed out waiting for PICO packet: {readings}")

            # Release grip first to clear startup latch
            _pub_until(
                pico_packet(),
                lambda rs: all(r["calibrated"] and not r["held"] for r in rs),
            )
            policy_zero = np.zeros(wrapped_r2.action_space.shape, dtype=np.float32)
            wrapped_r2.step(policy_zero)

            # Squeeze both grips to anchor current ready pose
            _pub_until(
                pico_packet(left={"grip": 1.0}, right={"grip": 1.0}),
                lambda rs: all(r["held"] for r in rs),
            )
            obs, _, _, _, info = wrapped_r2.step(policy_zero)
            assert "intervene_action" in info
            assert "intervene_flag" in info

            # Move right controller 4 cm forward (-Z in PICO -> +X in robot base) and close right gripper (A)
            tcp_before = obs["state"]["tcp_pose"].copy()
            _pub_until(
                pico_packet(
                    {"A": True},
                    left={"grip": 1.0},
                    right={"grip": 1.0, "position": [0.0, 0.0, -0.04]},
                ),
                lambda rs: rs[1]["position_delta"][0] > 0.03 and rs[1]["grip_close"],
            )
            wrapped_r2.step(policy_zero)
            # The stream carries the right TCP forward while the left stays anchored.
            assert _wait_until(
                lambda: (
                    raw_r2._get_observation()["state"]["tcp_pose"][6]
                    > tcp_before[6] + 0.008
                )
            )
            obs = raw_r2._get_observation()
            assert np.allclose(obs["state"]["tcp_pose"][:3], tcp_before[:3], atol=2e-3)
            assert obs["state"]["gripper_position"][1] == pytest.approx(0.0)
        finally:
            wrapped_r2.close()

        # 6. _run_pico_teleop in test_r2_env drives right arm independently when left controller is untracked
        from toolkits.realworld_check.test_r2_env import _run_pico_teleop

        solo_env = R2ReachEnv(
            override_cfg={
                "is_dummy": False,
                "enable_camera_player": False,
                "step_frequency": 10000.0,
                "reset_joint_qpos": tuple(
                    float(x)
                    for x in np.concatenate([R2_LEFT_READY_QPOS, R2_RIGHT_READY_QPOS])
                ),
            },
            worker_info=None,
            robot_info=_robot_info(R2Config(node_rank=0, cameras=[])),
            env_idx=0,
        )
        try:
            solo_obs0, _ = solo_env.reset(seed=6)
            tcp0 = solo_obs0["state"]["tcp_pose"].copy()
            zmq = pico_transport.zmq
            # Left controller untracked ([0,0,0,0] quat), right controller squeezed and moved forward
            frames = [
                pico_packet(
                    left={"orientation": [0.0, 0.0, 0.0, 0.0], "grip": 0.0},
                    right={"grip": 0.0},
                ),
                pico_packet(
                    left={"orientation": [0.0, 0.0, 0.0, 0.0], "grip": 0.0},
                    right={"grip": 1.0},
                ),
                pico_packet(
                    {"A": True},
                    left={
                        "orientation": [0.0, 0.0, 0.0, 0.0],
                        "grip": 0.0,
                        "axis": [0.0, 0.8],
                    },
                    right={
                        "grip": 1.0,
                        "position": [0.0, 0.0, -0.06],
                        "axis": [-0.6, 0.0],
                    },
                ),
                pico_packet(
                    left={
                        "orientation": [0.0, 0.0, 0.0, 0.0],
                        "grip": 0.0,
                        "axis": [0.0, 0.8],
                    },
                    right={
                        "grip": 0.0,
                        "position": [0.0, 0.0, -0.06],
                        "axis": [-0.6, 0.0],
                    },
                ),
            ]
            step_counter = {"i": 0}
            orig_step = solo_env.step

            def _SteppingWithPackets(action):
                idx = min(step_counter["i"], len(frames) - 1)
                zmq.frame = frames[idx]
                time.sleep(0.015)
                step_counter["i"] += 1
                return orig_step(action)

            zmq.frame = frames[0]
            solo_env.step = _SteppingWithPackets
            final_obs = _run_pico_teleop(solo_env, zmq_addr=teleop_addr, max_steps=6)
            assert _wait_until(
                lambda: (
                    solo_env._get_observation()["state"]["tcp_pose"][6]
                    > tcp0[6] + 0.005
                )
            )
            assert solo_env._get_observation()["state"]["gripper_position"][
                1
            ] == pytest.approx(0.0)
            assert final_obs["state"]["base_velocity"][0] > 0.02
            assert final_obs["state"]["base_velocity"][2] > 0.02
        finally:
            solo_env.close()


def test_r2_env_on_hardware_uses_the_measured_waist_and_refuses_a_failed_reset():
    """R2Env solves teleop IK in the measured waist frame and never starts from a failed reset."""
    from robot_mocks import mocked_sdks

    from rlinf.envs.real.r2 import R2ReachEnv
    from rlinf.robotics import R2Config
    from rlinf.robotics.parts.arms.r2 import (
        R2_LEFT_READY_QPOS,
        _compute_r2_arm_fk_and_jacobian_matrix,
    )

    with mocked_sdks() as made:
        controller = made["rframe"].controller
        controller.joints.update({"J_AnklePitch": 0.2, "J_Knee": 0.3})
        cfg = R2Config(
            node_rank=0,
            enable_base=False,
            cameras=[],
            body_dof=21,
            end_effector_type="gripper",
        )
        env = R2ReachEnv(
            override_cfg={
                "is_dummy": False,
                "enable_camera_player": False,
                "step_frequency": 10000.0,
                "reset_duration": 0.2,
            },
            worker_info=None,
            robot_info=_robot_info(cfg),
            env_idx=0,
        )
        try:
            env._get_observation()
            fk = env.arm_kinematics("left").fk(R2_LEFT_READY_QPOS)
            measured, _, _, _ = _compute_r2_arm_fk_and_jacobian_matrix(
                "left", R2_LEFT_READY_QPOS, [0.2, 0.3, 0.0, 0.0, 0.0]
            )
            upright, _, _, _ = _compute_r2_arm_fk_and_jacobian_matrix(
                "left", R2_LEFT_READY_QPOS
            )
            assert np.allclose(fk[:3, 3], measured)
            assert np.linalg.norm(measured - upright) > 0.05

            # A reset that cannot run raises rather than starting an episode.
            env.robot.configure_fault_recovery(enable_fault_recovery=False)
            controller.report_health("M.ARM-E-501")
            with pytest.raises(RuntimeError, match="rest pose"):
                env.reset()
        finally:
            env.close()


def test_lekiwi_stops_when_wheel_observation_fails():
    from robot_mocks import mocked_sdks

    from rlinf.envs.real.lekiwi import LeKiwiDriveEnv
    from rlinf.robotics import LeKiwiConfig

    with mocked_sdks() as made:
        env = LeKiwiDriveEnv(
            {"enable_camera_player": False, "step_frequency": 1000.0},
            robot_info=_robot_info(LeKiwiConfig(node_rank=None, serial_port="fake")),
        )
        bus_cls = made["lerobot.motors.feetech"].FeetechMotorsBus
        bus = bus_cls.instances[-1]
        try:
            bus_cls.fail_read = True
            with pytest.raises(OSError, match="simulated read failure"):
                env.step(np.array([0.1, 0.0, 0.0]))
            assert any(bus.commands[-2].values())
            assert not any(bus.velocity.values())
        finally:
            bus_cls.fail_read = False
            env.close()


def test_lekiwi_stops_before_camera_retries_and_error(monkeypatch):
    from robot_mocks import mocked_sdks

    from rlinf.envs.real.lekiwi import LeKiwiDriveEnv
    from rlinf.robotics import LeKiwiConfig

    with mocked_sdks() as made:
        monkeypatch.setattr(
            made["cv2"].VideoCapture, "read", lambda self: (False, None)
        )
        env = LeKiwiDriveEnv(
            {
                "enable_camera_player": False,
                "step_frequency": 1000.0,
                "camera_names": {"0": "front"},
                "camera_max_age": 0.0,
            },
            robot_info=_robot_info(
                LeKiwiConfig(
                    node_rank=None,
                    serial_port="fake",
                    camera_serials=["0"],
                    camera_type="uvc",
                )
            ),
        )
        bus = made["lerobot.motors.feetech"].FeetechMotorsBus.instances[-1]
        initial_commands = len(bus.commands)
        initial_opens = len(made["cv2"].opens)
        try:
            with ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(env.step, np.array([0.1, 0.0, 0.0]))
                deadline = time.monotonic() + 2
                while len(bus.commands) < initial_commands + 2:
                    assert time.monotonic() < deadline, "Camera wait delayed the stop"
                    time.sleep(0.01)
                assert not future.done(), "Camera should still be waiting for a frame"
                assert any(bus.commands[-2].values())
                assert not any(bus.velocity.values())
                with pytest.raises(RuntimeError, match="still delivers no frame"):
                    future.result(timeout=15)
            assert not any(bus.velocity.values())
            assert len(made["cv2"].opens) == initial_opens + 2
        finally:
            env.close()


def test_record_video_skips_frames_a_chunk_did_not_render(tmp_path):
    from rlinf.envs.wrappers.record_video import RecordVideo

    chunk_size = 4

    def observation(value):
        return {
            "main_images": torch.full((1, 8, 8, 3), value, dtype=torch.uint8),
            "wrist_images": None,
        }

    class ChunkEnv(gym.Env):
        num_envs = 1
        seed = 0

        def chunk_step(self, actions):
            # SIMPLE renders only the last observation of a non-terminal chunk.
            return (
                [None] * (chunk_size - 1) + [observation(7)],
                torch.zeros((1, chunk_size)),
                torch.zeros((1, chunk_size), dtype=torch.bool),
                torch.zeros((1, chunk_size), dtype=torch.bool),
                [{} for _ in range(chunk_size)],
            )

    env = RecordVideo(
        ChunkEnv(),
        OmegaConf.create({"video_base_dir": str(tmp_path), "info_on_video": False}),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        env.chunk_step(None)

    assert len(env.render_images) == 1
    assert np.all(env.render_images[0] == 7)


class _RecordingScene:
    """Stand-in for a SAPIEN scene that records the cameras it is asked for."""

    def __init__(self):
        self.cameras = []
        self.steps = 0

    def add_camera(self, name, width, height, fovy, near, far):
        self.cameras.append((name, near, far))
        return name

    def step(self):
        self.steps += 1


def _fake_robotwin_camera_class():
    """A class shaped like RoboTwin's envs.camera.Camera, with its 0.1 m near."""

    class Camera:
        def __init__(self, bias=0, random_head_camera_dis=0, **kwags):
            self.bias = bias

        def load_camera(self, scene):
            near, far = 0.1, 100
            self.head = scene.add_camera(
                name="head", width=320, height=240, fovy=1.0, near=near, far=far
            )
            self.left = scene.add_camera(
                name="left", width=320, height=240, fovy=1.0, near=near, far=far
            )
            scene.step()

    return Camera


def test_each_robotwin_camera_uses_its_own_tasks_near_plane():
    # A training and an evaluation env in one worker build their cameras from
    # their own task arguments, in any order, on every reset.
    camera_cls = _fake_robotwin_camera_class()
    robotwin_env.install_camera_near_plane(camera_cls)
    train_scene, eval_scene = _RecordingScene(), _RecordingScene()

    train_camera = camera_cls(bias=0.1, camera_near=0.01)
    eval_camera = camera_cls(bias=0.1, camera_near=0.05)
    eval_camera.load_camera(eval_scene)
    train_camera.load_camera(train_scene)

    assert train_scene.cameras == [("head", 0.01, 100), ("left", 0.01, 100)]
    assert eval_scene.cameras == [("head", 0.05, 100), ("left", 0.05, 100)]
    assert (train_camera.head, train_camera.bias) == ("head", 0.1)
    assert train_scene.steps == 1  # other scene calls reach the real scene


@pytest.mark.parametrize("task_args", [{}, {"camera_near": None}])
def test_a_robotwin_camera_without_a_near_plane_keeps_robotwins_value(task_args):
    camera_cls = _fake_robotwin_camera_class()
    robotwin_env.install_camera_near_plane(camera_cls)
    robotwin_env.install_camera_near_plane(camera_cls)  # a second install is a no-op
    scene = _RecordingScene()

    camera_cls(**task_args).load_camera(scene)

    assert [near for _, near, _ in scene.cameras] == [0.1, 0.1]


@pytest.mark.parametrize(
    ("env_cfg", "expected_near"),
    [({}, robotwin_env.DEFAULT_CAMERA_NEAR), ({"camera_near": None}, None)],
)
def test_robotwin_env_passes_its_camera_near_to_robotwin(
    monkeypatch, env_cfg, expected_near
):
    # Fake the RoboTwin modules RoboTwinEnv imports; capture what it hands over.
    camera_cls = _fake_robotwin_camera_class()
    handed_over = {}

    class FakeVectorEnv:
        def __init__(self, task_config, n_envs, env_seeds):
            handed_over.update(task_config=task_config, n_envs=n_envs)

    for name in ("envs", "robotwin", "robotwin.envs"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(
        sys.modules, "envs.camera", types.SimpleNamespace(Camera=camera_cls)
    )
    monkeypatch.setitem(
        sys.modules,
        "robotwin.envs.vector_env",
        types.SimpleNamespace(VectorEnv=FakeVectorEnv),
    )
    monkeypatch.setattr(robotwin_env.mp, "set_start_method", lambda *a, **k: None)
    monkeypatch.setenv("ASSETS_PATH", "unused")

    env = robotwin_env.RoboTwinEnv.__new__(robotwin_env.RoboTwinEnv)
    env.cfg = OmegaConf.create(
        {
            "assets_path": "/assets",
            "task_config": {"task_name": "place_shoe"},
            **env_cfg,
        }
    )
    env.num_envs = 2
    env.reset_state_ids = torch.tensor([7, 8])
    env._init_env()

    assert handed_over["task_config"]["camera_near"] == expected_near
    assert handed_over["task_config"]["task_name"] == "place_shoe"
    assert "camera_near" not in env.cfg.task_config  # the config is not modified
    assert camera_cls._rlinf_camera_near_installed


@pytest.mark.parametrize("state", ["parked", "unparked", "faulted", "close_error"])
def test_arx5_close_releases_sessions_and_executors(monkeypatch, state):
    from robot_mocks.sdks import arx5

    from rlinf.envs.real.arx5 import DualARX5Env
    from rlinf.robotics import DualARX5Config

    sdk = arx5()["bimanual"]
    monkeypatch.setitem(sys.modules, "bimanual", sdk)
    signals = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}
    env = DualARX5Env(
        {
            "require_camera": False,
            "close_joint_timeout_s": 0.01,
            "joint_return_stall_timeout_s": 0.01,
        },
        robot_info=_robot_info(DualARX5Config(node_rank=0)),
    )
    robot = env.robot
    executors = env._arm_executors
    # Start the workers so shutdown is exercised as well as SDK release.
    for executor in executors:
        executor.submit(lambda: None).result(timeout=5)
    devices = sdk.SingleArm.instances
    for device in devices:
        if state == "unparked":
            device.joints[1:3] = 1.0
            device.stalled = True
        elif state == "faulted":
            device.fault = "latched fault"
    if state == "close_error":
        devices[-1].close_error = True
        with pytest.raises(RuntimeError, match="SDK close failed"):
            env.close()
    else:
        env.close()
    env.close()
    assert all(device.close_count == 1 for device in devices)
    assert all(not owner.is_connected for owner in robot.owners())
    assert env.robot is None
    assert env._arms is None
    assert env._arm_executors is None
    assert env._closed
    assert {s: signal.getsignal(s) for s in signals} == signals
    for executor in executors:
        with pytest.raises(RuntimeError, match="shutdown"):
            executor.submit(lambda: None)


@pytest.mark.parametrize("failed_component", ["right_arm", "camera"])
def test_arx5_failed_startup_rolls_back_open_sessions(monkeypatch, failed_component):
    import cv2
    from robot_mocks.sdks import arx5

    from rlinf.envs.real.arx5 import DualARX5Env
    from rlinf.robotics import DualARX5Config

    sdk = arx5()["bimanual"]
    hardware = DualARX5Config(node_rank=0)
    if failed_component == "right_arm":
        sdk.SingleArm.fail_can_port = "can3"
        message, opened_count = "CAN open failed", 1
    else:
        hardware.camera_type = "v4l2"
        hardware.base_camera_serials = ["/dev/video-test"]
        monkeypatch.setattr(
            cv2, "VideoCapture", Mock(side_effect=RuntimeError("camera open failed"))
        )
        message, opened_count = "camera open failed", 2
    monkeypatch.setitem(sys.modules, "bimanual", sdk)
    signals = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}
    with pytest.raises(RuntimeError, match=message):
        DualARX5Env(
            {"require_camera": False},
            robot_info=_robot_info(hardware),
        )
    assert len(sdk.SingleArm.instances) == opened_count
    assert all(device.close_count == 1 for device in sdk.SingleArm.instances)
    assert {s: signal.getsignal(s) for s in signals} == signals


def test_arx5_empty_camera_config_explains_how_to_find_devices():
    from rlinf.envs.real.arx5 import DualARX5Env
    from rlinf.robotics import DualARX5Config

    with pytest.raises(ValueError, match="ls -l /dev/v4l/by-path/"):
        DualARX5Env({}, robot_info=_robot_info(DualARX5Config(node_rank=0)))


@pytest.mark.parametrize(
    "teleop",
    ["none", "pico", [{"pico": {"drives": "left"}}, {"pico": {"drives": "right"}}]],
)
def test_arx5_episode_controls_follow_teleop_selection(monkeypatch, teleop):
    from robot_mocks.sdks import arx5

    from rlinf.envs.real.arx5 import DualARX5Env
    from rlinf.envs.real.wrappers.episode import PicoEpisodeControlWrapper
    from rlinf.robotics import DualARX5Config

    monkeypatch.setitem(sys.modules, "bimanual", arx5()["bimanual"])
    env = DualARX5Env(
        {"require_camera": False}, robot_info=_robot_info(DualARX5Config(node_rank=0))
    )
    try:
        expected = () if teleop == "none" else (PicoEpisodeControlWrapper,)
        assert env.episode_wrappers({"teleop": teleop}) == expected
    finally:
        env.close()
    dummy = DualARX5Env({"is_dummy": True})
    try:
        assert dummy.episode_wrappers({"teleop": teleop}) == ()
    finally:
        dummy.close()


@pytest.mark.parametrize("max_step", [0, 0.02])
def test_arx5_can_move_back_from_outside_workspace(monkeypatch, max_step):
    from robot_mocks.sdks import arx5

    from rlinf.envs.real.arx5 import DualARX5Env
    from rlinf.robotics import DualARX5Config

    sdk = arx5()["bimanual"]
    monkeypatch.setitem(sys.modules, "bimanual", sdk)
    env = DualARX5Env(
        {"require_camera": False, "max_step": max_step, "reset_joint_timeout_s": 0.01},
        robot_info=_robot_info(DualARX5Config(node_rank=0)),
    )
    try:
        for device in sdk.SingleArm.instances:
            device.pose[0] = 1.01
        action = np.tile([0.9, 0, 0, 1, 0, 0, 0, 1, 0, 0], 2)
        env.step(action)
        expected_x = 0.9 if max_step == 0 else 0.99
        for device in sdk.SingleArm.instances:
            assert device.cartesian_targets[-1][0] == pytest.approx(expected_x)
        # An out-of-range request is still clipped to the workspace boundary.
        action[0] = action[10] = 2.0
        env.step(action)
        for device in sdk.SingleArm.instances:
            assert device.cartesian_targets[-1][0] <= 1.0
            device.pose[0] = 1.01
            device.stalled = True
        with pytest.raises(ValueError, match="reset pose is outside the workspace"):
            env.reset()
    finally:
        env.close()


def test_arx5_joint_reset_qpos_uses_radians():
    from rlinf.envs.real.arx5 import DualARX5Env, DualARX5EnvConfig

    target = np.array([[0.1, 0.2, 0.3, -0.1, 0.1, 0.1]] * 2)
    config = DualARX5EnvConfig(joint_reset_qpos=target.tolist())
    np.testing.assert_array_equal(config.joint_reset_qpos, target)
    override = {
        "is_dummy": True,
        "joint_reset_qpos": target.tolist(),
        "max_step": 0.03,
        "max_step_rad": 0.4,
    }
    env = DualARX5Env(override)
    try:
        np.testing.assert_allclose(env.config.joint_reset_qpos, target)
        assert env.config.max_step == 0.03
        assert env.config.max_step_rad == 0.4
    finally:
        env.close()


@pytest.mark.parametrize(
    "override",
    [
        {"joint_reset_qpos": [[0] * 5] * 2},
        {"joint_reset_qpos": [[0, 5, 5, 0, 0, 0]] * 2},
        {"joint_reset_qpos": [[float("nan")] * 6] * 2},
        {"max_step": -0.01},
        {"max_step_rad": float("inf")},
        {"rotation_repr": "euler"},
    ],
)
def test_arx5_rejects_invalid_shared_control_settings(override):
    from rlinf.envs.real.arx5 import DualARX5EnvConfig

    with pytest.raises(ValueError):
        DualARX5EnvConfig(**override)


def test_arx5_collection_composes_shared_names_and_preserves_run_settings(monkeypatch):
    from hydra import compose, initialize_config_dir

    from rlinf.envs.real.arx5 import DualARX5EnvConfig
    from rlinf.robotics import DualARX5Config

    root = Path(__file__).resolve().parents[2]
    config_dir = root / "examples/embodiment/config"
    monkeypatch.setenv("EMBODIED_PATH", str(config_dir.parent))
    with initialize_config_dir(version_base="1.1", config_dir=str(config_dir)):
        arx = compose(config_name="collect_data_dual_arx5")
    base = OmegaConf.load(config_dir / "env/realworld_dual_arx5_tcp_rot6d.yaml")
    base_cfg = DualARX5EnvConfig(**OmegaConf.to_container(base.override_cfg))
    assert base_cfg.enforce_workspace_bounds is True
    assert base_cfg.max_step_rad == 0.15
    assert base_cfg.step_frequency == 10
    assert base_cfg.joint_return_speed_deg_s == 10
    assert base_cfg.joint_return_acceleration_deg_s2 == 30
    assert base_cfg.joint_return_slowdown_deg == 3
    assert base_cfg.joint_return_stall_timeout_s == 2
    assert arx.env.eval.auto_reset is False
    assert arx.env.eval.max_episode_steps == 1000
    assert arx.env.eval.ignore_terminations is False
    assert arx.env.eval.no_gripper is False
    cfg = DualARX5EnvConfig(
        **OmegaConf.to_container(arx.env.eval.override_cfg, resolve=True)
    )
    assert cfg.step_frequency == arx.env.eval.data_collection.fps == 30
    assert cfg.enforce_workspace_bounds is False
    assert cfg.max_step == 0.02
    assert cfg.max_step_rad == 0.5
    assert cfg.reset_joint_timeout_s == 10
    assert cfg.close_joint_timeout_s == 30
    assert cfg.close_park_max_deg == 0.5
    hardware = arx.cluster.node_groups[0].hardware.configs[0]
    hardware_cfg = DualARX5Config(**OmegaConf.to_container(hardware))
    assert hardware_cfg.base_camera_serials == []
    assert hardware_cfg.left_camera_serials == []
    assert hardware_cfg.right_camera_serials == []
    assert hardware_cfg.camera_rotations == {}
    assert "pico_reward_wrapper" not in arx.env.eval
    assert hardware_cfg.left_urdf_path is None
    assert hardware_cfg.right_urdf_path is None
    assert arx.env.eval.data_collection.get("resume", False) is False
    assert arx.env.eval.data_collection.export_format == "lerobot_dataset"
    for name in ("joint_reset_qpos", "rotation_repr"):
        assert name in arx.env.eval.override_cfg
    disabled = DualARX5EnvConfig(max_step=0, max_step_rad=0)
    assert disabled.max_step == 0
    assert disabled.max_step_rad == 0


def test_arx5_collection_preserves_pico_control_and_calibration_defaults(monkeypatch):
    from hydra import compose, initialize_config_dir

    from rlinf.envs.real.wrappers.teleop.pico_config import split_dual_config
    from rlinf.robotics.parts.transports.pico import PicoExpert

    config_dir = Path(__file__).resolve().parents[2] / "examples/embodiment/config"
    monkeypatch.setenv("EMBODIED_PATH", str(config_dir.parent))
    monkeypatch.setattr(PicoExpert, "start", lambda self: None)
    with initialize_config_dir(version_base="1.1", config_dir=str(config_dir)):
        cfg = compose(config_name="collect_data_dual_arx5")
    pico_cfg = OmegaConf.to_container(cfg.env.eval.pico, resolve=True)
    assert pico_cfg.pop("hold_current_when_inactive") is True
    for side_cfg in split_dual_config(pico_cfg):
        reader = PicoExpert(**side_cfg)
        assert reader.zmq_addr == "tcp://127.0.0.1:5555"
        assert reader.control_trigger == "grip"
        assert reader.control_threshold == 0.85
        assert reader.gripper_close_threshold == 0.5
        assert reader.gripper_trigger == "trigger"
        assert reader.position_scale == reader.rotation_scale == 1.0
        assert reader.max_stale_s == 0.2
        assert reader.calibration_enabled is True
        assert reader.require_calibration is True
        assert reader.auto_calibrate_on_start is True
        assert reader.calibration_button is None
        assert reader.calibration_threshold == 0.5
        np.testing.assert_array_equal(reader.head_forward_axis, [0, 0, -1])
        np.testing.assert_array_equal(reader.base_position, [0, 0, 0])


@pytest.mark.parametrize(
    "field,value",
    [
        ("auto_reset", False),
        ("ignore_terminations", True),
        ("early_stop_on_done", True),
        ("total_num_envs", 2),
        ("data_collection", {"enabled": True}),
    ],
)
def test_arx5_pico_eval_rejects_incompatible_lifecycle(field, value):
    from rlinf.envs.real.arx5 import DualARX5Env
    from rlinf.envs.real.wrappers.episode.pico_eval import PicoEvalControlWrapper

    base = DualARX5Env({"is_dummy": True})
    try:
        with pytest.raises(ValueError, match="pico_reward_wrapper"):
            PicoEvalControlWrapper.from_cfg(
                base, {"max_steps_per_rollout_epoch": 20, field: value}
            )
    finally:
        base.close()


def test_arx5_observe_does_not_execute_actions_and_honors_stop(monkeypatch):
    from robot_mocks.sdks import arx5

    from rlinf.envs.real.arx5 import DualARX5Env
    from rlinf.robotics import DualARX5Config

    sdk = arx5()["bimanual"]
    monkeypatch.setitem(sys.modules, "bimanual", sdk)
    base = DualARX5Env(
        {"require_camera": False}, robot_info=_robot_info(DualARX5Config(node_rank=0))
    )
    try:
        before = [device.pose.copy() for device in sdk.SingleArm.instances]
        observation = base.observe()
        assert observation["state"]["tcp_pose_rot6d"].shape == (18,)
        assert base._steps == 0
        for device, pose in zip(sdk.SingleArm.instances, before):
            np.testing.assert_array_equal(device.pose, pose)
        base.request_stop()
        with pytest.raises(KeyboardInterrupt):
            base.observe()
    finally:
        base.close()


@pytest.mark.parametrize("button,reward", [("X", 1.0), ("A", 0.0)])
def test_arx5_pico_eval_stops_chunk_and_closes_owned_reader(
    monkeypatch, button, reward
):
    from robot_mocks import mocked_sdks
    from robot_mocks.sdks import arx5
    from robot_mocks.teleop import SCRIPTED_OPERATOR, pico_packet

    from rlinf.envs.real.arx5 import DualARX5Env
    from rlinf.envs.real.wrappers import build_stack
    from rlinf.robotics import DualARX5Config

    with mocked_sdks(extra=arx5()) as sdks:
        from rlinf.robotics.parts.transports import pico as transport

        monkeypatch.setattr(transport, "zmq", sdks["zmq"])
        base = DualARX5Env(
            {
                "require_camera": False,
                "joint_reset_qpos": [[0.0] * 6] * 2,
                "step_frequency": 20,
            },
            robot_info=_robot_info(DualARX5Config(node_rank=0)),
        )
        env = build_stack(
            base,
            {
                "teleop": "none",
                "pico_reward_wrapper": "eval",
                "max_steps_per_rollout_epoch": 20,
                "pico": {"zmq_addr": SCRIPTED_OPERATOR},
            },
        )
        # The fake publisher presses B at phase 5; the real reader and wrapper
        # still process the packet and wait for that rising edge.
        transport.zmq.operator_started = time.monotonic() - 4.5
        sockets = []
        try:
            obs, _ = env.reset()
            assert all(
                device.gripper == 5.0 for device in sdks["bimanual"].SingleArm.instances
            )
            assert obs["state"]["tcp_pose_rot6d"].shape == (18,)
            sockets = list(transport.zmq.sockets)
            for socket in sockets:
                socket.address = "mock://controlled"
            transport.zmq.frame = pico_packet({button: True})
            action = np.zeros(20, dtype=np.float32)
            done = False
            for count in range(1, 11):
                _, result_reward, done, _, info = env.step(action)
                if done:
                    break
            assert done and result_reward == reward
            assert info["pico_episode_event"] == (
                "end_success" if reward else "end_failure"
            )
            # The button decides success, not whatever the task reported.
            assert info["success"] is (reward == 1.0)
            executed = base._steps
            transport.zmq.frame = pico_packet({"B": True})
            for _ in range(20 - count):
                assert not env.step(action)[2]
            assert base._steps == executed
            # The budget is exhausted: final auto-reset must not move or wait for B.
            final, _ = env.reset()
            assert final is not None and base._steps == executed
        finally:
            env.close()
            env.close()
        assert all(socket.closed for socket in sockets)
        assert all(
            device.close_count == 1 for device in sdks["bimanual"].SingleArm.instances
        )


@pytest.mark.parametrize("failed", [False, True])
def test_arx5_eval_worker_closes_resources_after_result_or_error(monkeypatch, failed):
    import asyncio
    import inspect
    import logging

    from robot_mocks.sdks import arx5

    from rlinf.envs.real.arx5 import DualARX5Env
    from rlinf.robotics import DualARX5Config
    from rlinf.workers.env.env_worker import EnvWorker

    sdk = arx5()["bimanual"]
    monkeypatch.setitem(sys.modules, "bimanual", sdk)
    base = DualARX5Env(
        {"require_camera": False}, robot_info=_robot_info(DualARX5Config(node_rank=0))
    )
    # Only the scheduler constructor is bypassed; cleanup runs on a real env
    # and real drivers backed by the external SDK fake.
    worker = object.__new__(EnvWorker)
    worker.eval_env_list = [base]
    worker.should_stop = False
    worker._active_proxy_eval_tasks = {}
    worker._logger = logging.getLogger("arx5-cleanup-test")
    worker._stacklevel = 1

    async def close():
        worker._eval_future = asyncio.get_running_loop().create_future()
        if failed:
            worker._eval_future.set_exception(RuntimeError("evaluation failed"))
            await worker.close_eval_envs()
            assert isinstance(worker._eval_future.exception(), RuntimeError)
        else:
            worker._eval_future.set_result({})
            await worker.close_eval_envs()

    try:
        asyncio.run(close())
        assert worker.should_stop
        assert base._closed
        assert all(device.close_count == 1 for device in sdk.SingleArm.instances)
        # Calling evaluate() after close_eval_envs() must return immediately
        # without resetting should_stop or touching closed envs.
        assert asyncio.run(inspect.unwrap(EnvWorker.evaluate)(worker, None, None)) == {}
        assert worker.should_stop
    finally:
        base.close()


@pytest.mark.parametrize("cooperative", [False, True])
def test_arx5_eval_keeps_noncooperative_simulators_on_original_thread(cooperative):
    import asyncio
    import inspect
    import threading

    from rlinf.envs.real import RealWorldEnv
    from rlinf.envs.real.arx5 import DualARX5Env
    from rlinf.workers.env.env_worker import EnvWorker
    from rlinf.workers.env.rtc_env_worker import RTCEnvWorker

    env = DualARX5Env({"is_dummy": True}) if cooperative else gym.make("CartPole-v1")
    wrapped = object.__new__(RealWorldEnv)
    wrapped.env = SimpleNamespace(envs=[env])
    worker = object.__new__(EnvWorker)
    worker.eval_env_list = [wrapped if cooperative else env]
    worker.eval_assignment = SimpleNamespace(cfg={}, scoped=lambda metrics: {})
    worker._eval_future = None
    worker.should_stop = False
    worker.eval_rollout_epoch = 0
    worker.n_eval_chunk_steps = 1
    worker.model_cfg = SimpleNamespace(num_action_chunks=1)
    worker.stage_num = 1
    worker.eval_enable_offload = False
    caller_thread = threading.current_thread()
    eval_threads = []
    orig_evaluate = EnvWorker._evaluate

    def record_thread(self, *args, **kwargs):
        eval_threads.append(threading.current_thread())
        return orig_evaluate(self, *args, **kwargs)

    worker._evaluate = record_thread.__get__(worker, EnvWorker)
    try:
        # Unwrap only the scheduler's timing decorator; execute the actual worker.
        result = asyncio.run(
            inspect.unwrap(EnvWorker.evaluate)(worker, object(), object())
        )
        assert result == {}
        assert worker._eval_future is None
        assert (eval_threads[0] is not caller_thread) == cooperative

        # Subclasses with a sync evaluate() override never report cooperative stop.
        rtc_worker = object.__new__(RTCEnvWorker)
        rtc_worker.eval_env_list = [wrapped]
        assert not rtc_worker.supports_cooperative_stop()
    finally:
        env.close()


def test_eval_budget_steps_decoupled_from_cooperative_and_validated():
    from rlinf.envs.real import RealWorldEnv
    from rlinf.envs.real.arx5 import DualARX5Env
    from rlinf.envs.real.wrappers.episode.pico_eval import PicoEvalControlWrapper
    from rlinf.workers.env.env_worker import EnvWorker

    base = DualARX5Env({"is_dummy": True})
    pico_env = PicoEvalControlWrapper(base, budget_steps=100)
    try:
        with pytest.raises(ValueError, match="positive integer"):
            pico_env.set_eval_budget_steps(0)

        wrapped = object.__new__(RealWorldEnv)
        wrapped.env = SimpleNamespace(envs=[pico_env])
        worker = object.__new__(EnvWorker)
        worker.eval_env_list = [wrapped]
        worker.eval_assignment = SimpleNamespace(
            cfg=OmegaConf.create({"auto_reset": True}), scoped=lambda metrics: {}
        )
        worker.eval_rollout_epoch = 2
        worker.n_eval_chunk_steps = 3
        worker.model_cfg = SimpleNamespace(num_action_chunks=5)
        worker.stage_num = 1
        worker.eval_enable_offload = False

        # Even with cooperative=False, _evaluate() propagates the floor-divided
        # budget via set_eval_budget_steps without passing options to reset().
        worker.eval_rollout_epoch = 1
        worker.n_eval_chunk_steps = 0
        with pytest.raises(ValueError, match="positive integer"):
            worker._evaluate(None, None, cooperative=False)

        # Positive budget propagates cleanly and rejects reset(options=...).
        seen_reset_kwargs = []

        def fake_reset(**kwargs):
            seen_reset_kwargs.append(kwargs)
            raise RuntimeError("stop after reset")

        wrapped.reset = fake_reset
        worker.eval_rollout_epoch = 2
        worker.n_eval_chunk_steps = 3
        worker.eval_num_envs_per_stage = 1
        worker.eval_prev_done = [None]
        with pytest.raises(RuntimeError, match="stop after reset"):
            worker._evaluate(None, None, cooperative=False)
        assert pico_env.budget_steps == 30
        assert seen_reset_kwargs == [{}]
    finally:
        pico_env.close()


def test_record_video_close_flushes_to_subdir_and_is_idempotent(tmp_path, monkeypatch):
    from rlinf.envs.wrappers.record_video import RecordVideo

    class ClosingEnv(gym.Env):
        def __init__(self):
            self.seed = 7
            self.closed = False

        def close(self):
            self.closed = True
            del self.seed

    writers = []

    class FakeVideoWriter:
        def __init__(self, path, fps):
            self.path = Path(path)
            self.fps = fps
            self.frames = []
            self.closed = False

        def append_data(self, frame):
            self.frames.append(frame)

        def close(self):
            self.closed = True
            self.path.write_bytes(b"mp4")

    def fake_get_writer(path, fps):
        writer = FakeVideoWriter(path, fps)
        writers.append(writer)
        return writer

    monkeypatch.setattr(
        "rlinf.envs.wrappers.record_video.imageio.get_writer",
        fake_get_writer,
    )

    env = ClosingEnv()
    video_cfg = SimpleNamespace(
        video_base_dir=str(tmp_path),
        fps=10,
        info_on_video=False,
        extra_info_on_video=[],
    )
    wrapper = RecordVideo(env, video_cfg, video_sub_dir="named_task")
    wrapper.render_images = [np.zeros((8, 8, 3), dtype=np.uint8)]
    wrapper.close()
    assert env.closed
    expected_path = tmp_path / "seed_7" / "named_task" / "0.mp4"
    assert expected_path.exists()
    assert len(writers) == 1
    assert writers[0].path == expected_path
    assert writers[0].fps == 10
    assert len(writers[0].frames) == 1
    assert writers[0].closed
    wrapper.close()
    assert len(writers) == 1

    # Partial flush failure still closes the wrapped env and stays idempotent.
    env2 = ClosingEnv()
    wrapper2 = RecordVideo(env2, video_cfg, video_sub_dir="retry_task")
    wrapper2.render_images = [np.zeros((8, 8, 3), dtype=np.uint8)]
    monkeypatch.setattr(
        "rlinf.envs.wrappers.record_video.os.makedirs",
        lambda *a, **kw: (_ for _ in ()).throw(OSError("disk full")),
    )
    with pytest.raises(OSError, match="disk full"):
        wrapper2.close()
    assert env2.closed
    wrapper2.close()


def test_embodied_eval_runner_logs_metrics_before_close_eval_envs(tmp_path):
    from rlinf.runners.embodied_eval_runner import EmbodiedEvalRunner

    events = []

    class ImmediateHandle:
        def __init__(self, value=None, error=None):
            self._value = value
            self._error = error

        def wait(self):
            if self._error is not None:
                raise self._error
            return self._value

    runner = object.__new__(EmbodiedEvalRunner)
    runner.session_server = None
    runner.session_router = None
    runner._session_stopped = False
    runner._env_stopped = False
    runner._session_serve_handles = []
    runner.logger = SimpleNamespace(
        info=lambda msg: events.append(("log", msg)),
        warning=lambda msg: events.append(("warn", msg)),
    )
    runner.metric_logger = SimpleNamespace(
        log_path=str(tmp_path),
        log=lambda step, data: events.append(("metric_log", data)),
        finish=lambda: events.append(("metric_finish", None)),
    )
    runner.evaluate = lambda: {"success_rate": 1.0}
    runner.env = SimpleNamespace(
        supports_cooperative_stop=lambda: ImmediateHandle([True]),
        close_eval_envs=lambda: (
            events.append(("close_eval_envs", None))
            or ImmediateHandle(error=RuntimeError("park timeout"))
        ),
        shutdown=lambda: events.append(("env_shutdown", None)),
    )

    with pytest.raises(RuntimeError, match="park timeout"):
        runner.run()

    names = [name for name, _ in events]
    assert names == [
        "log",
        "metric_log",
        "close_eval_envs",
        "env_shutdown",
        "metric_finish",
    ]


def test_env_worker_close_eval_envs_closes_all_stages_and_keeps_active_future():
    import asyncio
    import inspect
    import logging
    import threading

    from rlinf.workers.env.env_worker import EnvWorker

    closed = []

    def fail_close():
        closed.append("stage0")
        raise RuntimeError("stage0 close failed")

    worker = object.__new__(EnvWorker)
    worker.eval_env_list = [
        SimpleNamespace(close=fail_close),
        SimpleNamespace(close=lambda: closed.append("stage1")),
    ]
    worker.should_stop = False
    worker._eval_future = None
    worker._active_proxy_eval_tasks = {}
    worker._logger = logging.getLogger("eval-close-stages-test")
    worker._stacklevel = 1

    with pytest.raises(RuntimeError, match="stage0 close failed"):
        asyncio.run(worker.close_eval_envs())
    assert closed == ["stage0", "stage1"]

    # Cancelling evaluate() must keep _eval_future until the executor thread finishes.
    entered = threading.Event()
    release = threading.Event()

    def blocked_eval(*_args, **_kwargs):
        entered.set()
        release.wait(5)
        return {}

    async def cancel_mid_eval():
        worker2 = object.__new__(EnvWorker)
        worker2.eval_env_list = [SimpleNamespace(supports_cooperative_stop=True)]
        worker2.should_stop = False
        worker2._eval_future = None
        worker2._evaluate_stoppable = blocked_eval
        task = asyncio.create_task(
            inspect.unwrap(EnvWorker.evaluate)(worker2, object(), object())
        )
        await asyncio.to_thread(entered.wait, 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert worker2._eval_future is not None and not worker2._eval_future.done()
        release.set()
        await asyncio.wait([worker2._eval_future])

    asyncio.run(cancel_mid_eval())


def test_data_collector_stop_propagates_teardown_exception():
    import asyncio
    import threading

    from examples.embodiment.collect_real_data import DataCollector

    collector = object.__new__(DataCollector)
    collector._stop_requested = threading.Event()
    collector._resources_closed = False
    collector.log_info = lambda *_a, **_kw: None
    collector.env = SimpleNamespace(
        request_stop=lambda: None,
        close=lambda: (_ for _ in ()).throw(RuntimeError("park failed")),
    )
    collector.replay_buffer = None

    async def run_and_stop():
        loop = asyncio.get_running_loop()
        collector._run_future = loop.create_future()
        collector._run_future.set_exception(RuntimeError("park failed"))
        await collector.stop()

    with pytest.raises(RuntimeError, match="park failed"):
        asyncio.run(run_and_stop())


def _ur_collection_env(hardware=None, **overrides):
    """Build a local UR collection env against caller-installed SDK fakes."""
    from rlinf.envs.real.ur5e import URCollectionEnv
    from rlinf.robotics import UR5eConfig

    config = {
        "ee_pose_limit_min": [-0.5, -0.5, 0.0, -np.pi, -np.pi, -np.pi],
        "ee_pose_limit_max": [0.5, 0.5, 0.8, np.pi, np.pi, np.pi],
        "reset_ee_pose": [0.4, 0.05, 0.3, 0.0, 0.0, np.pi / 2],
        "reset_duration": 0.001,
        "step_frequency": 1000.0,
        "enable_camera_player": False,
    }
    config.update(overrides)
    hardware = hardware or UR5eConfig(node_rank=0, robot_ip="192.0.2.40")
    return URCollectionEnv(config, robot_info=_robot_info(hardware))


@pytest.fixture
def ur_collection_env():
    from robot_mocks import mocked_sdks

    with mocked_sdks() as made:
        env = _ur_collection_env()
        try:
            yield env, made
        finally:
            env.close()


def test_ur_collection_connect_reset_and_zero_action_do_not_command_motion(
    ur_collection_env,
):
    from rlinf.robotics.actions import ActionKind

    env, made = ur_collection_env
    control = made["rtde_control"].RTDEControlInterface.instances[-1]
    assert env.action_space.shape == (6,)
    assert env.action_parts()[0].kind == ActionKind.CARTESIAN_DELTA
    np.testing.assert_array_equal(env.get_action_scale(), [0.02, 0.1, 1.0])

    first, _ = env.reset()
    for _ in range(2):
        observation, reward, terminated, truncated, info = env.step(np.zeros(6))

    assert control.commands == []
    assert set(first) == {"state"}
    assert set(first["state"]) == {"tcp_pose"}
    np.testing.assert_array_equal(
        first["state"]["tcp_pose"], observation["state"]["tcp_pose"]
    )
    assert env.observation_space.contains(observation)
    assert (reward, terminated, truncated, info) == (0.0, False, False, {})
    assert env.num_steps == 2
    env.reset()
    assert env.num_steps == 0
    assert control.commands == []


@pytest.mark.parametrize(
    "rotation_action",
    [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1], [1, -1, 1], [-1, -1, -1]],
)
def test_ur_collection_scales_deltas_and_composes_base_frame_rotation(
    ur_collection_env, rotation_action
):
    from scipy.spatial.transform import Rotation

    env, made = ur_collection_env
    control = made["rtde_control"].RTDEControlInterface.instances[-1]
    receive = made["rtde_receive"].RTDEReceiveInterface.instances[-1]
    receive.pose[3:] = Rotation.from_euler("xyz", [0.4, 0.2, 0.3]).as_rotvec().tolist()
    initial = np.asarray(receive.pose)
    env.step(np.r_[0.5, -0.5, 0.25, rotation_action])
    np.testing.assert_allclose(env.get_tcp_pose()[:3], initial[:3])
    assert control.servo_called.wait(1.0)
    sent = next(args[0] for name, args in control.commands if name == "servoL")
    np.testing.assert_allclose(sent[:3], initial[:3] + [0.01, -0.01, 0.005], atol=1e-7)
    expected = (
        Rotation.from_euler("xyz", np.asarray(rotation_action) * 0.1)
        * Rotation.from_rotvec(initial[3:])
    ).as_matrix()
    np.testing.assert_allclose(
        Rotation.from_rotvec(sent[3:]).as_matrix(), expected, atol=1e-7
    )


def test_ur_collection_uses_fresh_pose_and_observes_after_control_period(
    ur_collection_env, monkeypatch
):
    from types import SimpleNamespace

    from rlinf.envs.real.ur5e import base

    env, made = ur_collection_env
    receive = made["rtde_receive"].RTDEReceiveInterface.instances[-1]
    control = made["rtde_control"].RTDEControlInterface.instances[-1]
    receive.pose[0] = 0.41
    np.testing.assert_allclose(env.get_tcp_pose()[0], 0.41)
    events = []
    read_pose = receive.getActualTCPPose

    def measured_pose():
        events.append("read")
        return read_pose()

    def wait_for_motion(duration):
        events.append("wait")
        receive.pose[0] = 0.411

    monkeypatch.setattr(receive, "getActualTCPPose", measured_pose)
    monkeypatch.setattr(
        base, "time", SimpleNamespace(monotonic=lambda: 0.0, sleep=wait_for_motion)
    )
    observation, *_ = env.step(np.array([0.1, 0, 0, 0, 0, 0]))

    assert control.servo_called.wait(1.0)
    target = next(args[0] for name, args in control.commands if name == "servoL")
    np.testing.assert_allclose(target[0], 0.412, atol=1e-7)
    np.testing.assert_allclose(observation["state"]["tcp_pose"][0], 0.411)
    assert events == ["read", "wait", "read"]


@pytest.mark.parametrize(
    "start,translation,target",
    [
        ([0.499, -0.499, 0.799], [10, -10, 10], [0.5, -0.5, 0.8]),
        ([0.5001, 0.05, 0.3], [-0.1, 0, 0], [0.4981, 0.05, 0.3]),
        ([0.5001, 0.05, 0.3], [0.1, 0, 0], [0.5, 0.05, 0.3]),
        ([0.8, 0.05, 0.3], [-0.1, 0, 0], [0.78, 0.05, 0.3]),
        ([0.8, 0.05, 0.3], [0.1, 0, 0], [0.78, 0.05, 0.3]),
    ],
)
def test_ur_collection_clips_positions_and_bounds_recovery_steps(
    ur_collection_env, start, translation, target
):
    env, made = ur_collection_env
    receive = made["rtde_receive"].RTDEReceiveInterface.instances[-1]
    control = made["rtde_control"].RTDEControlInterface.instances[-1]
    receive.pose[:3] = start
    env.step(np.zeros(6))
    assert control.commands == []

    env.step(np.r_[translation, np.zeros(3)])
    assert control.servo_called.wait(1.0)
    sent = next(args[0] for name, args in control.commands if name == "servoL")
    np.testing.assert_allclose(sent[:3], target, atol=1e-7)
    assert (
        np.max(np.abs(np.asarray(sent[:3]) - start))
        <= env.config.action_scale[0] + 1e-7
    )


@pytest.mark.parametrize(
    "offset,action_z,target_offset", [(0.04, 0.5, 0.05), (0.4, 0, 0.3)]
)
def test_ur_collection_clips_orientation_across_the_pi_boundary(
    monkeypatch, offset, action_z, target_offset
):
    from robot_mocks import mocked_sdks
    from scipy.spatial.transform import Rotation

    with mocked_sdks() as made:
        receive_cls = made["rtde_receive"].RTDEReceiveInterface
        monkeypatch.setattr(
            receive_cls,
            "getActualTCPPose",
            lambda self: [0.4, 0.05, 0.3, 0, 0, -np.pi + offset],
        )
        env = _ur_collection_env(
            reset_ee_pose=[0.4, 0.05, 0.3, 0, 0, np.pi],
            ee_pose_limit_min=[-0.5, -0.5, 0, -0.1, -0.1, np.pi - 0.05],
            ee_pose_limit_max=[0.5, 0.5, 0.8, 0.1, 0.1, np.pi + 0.05],
        )
        try:
            env.step(np.array([0.1, 0, 0, 0, 0, action_z]))
            control = made["rtde_control"].RTDEControlInterface.instances[-1]
            assert control.servo_called.wait(1.0)
            target = next(
                args[0] for name, args in control.commands if name == "servoL"
            )
            np.testing.assert_allclose(
                Rotation.from_rotvec(target[3:]).as_matrix(),
                Rotation.from_euler("z", np.pi + target_offset).as_matrix(),
                atol=1e-7,
            )
        finally:
            env.close()


@pytest.mark.parametrize("step_ratio", [0.5, 1 - 1e-6, 1.0, 1 + 1e-6])
def test_ur_collection_rotation_limit_preserves_axis_and_bounds_angle(
    ur_collection_env, step_ratio
):
    from scipy.spatial.transform import Rotation

    env, made = ur_collection_env
    env.config.reset_ee_pose[3:] = 0
    env.config.ee_pose_limit_min[3:] = -1.5
    env.config.ee_pose_limit_max[3:] = [0.32, 0.12, 1.5]
    receive = made["rtde_receive"].RTDEReceiveInterface.instances[-1]
    receive.pose[3:] = Rotation.from_euler("xyz", [0.4, 0.2, 0.3]).as_rotvec().tolist()
    current = Rotation.from_quat(env.get_tcp_pose()[3:].astype(np.float64))
    target = Rotation.from_euler("xyz", [0.32, 0.12, 0.3])
    requested = (target * current.inv()).as_rotvec()
    angle = np.linalg.norm(requested)
    env.config.action_scale[1] = angle * step_ratio

    env.step(np.array([0.1, 0, 0, 0, 0, 0]))
    control = made["rtde_control"].RTDEControlInterface.instances[-1]
    assert control.servo_called.wait(1.0)
    sent = next(args[0] for name, args in control.commands if name == "servoL")
    actual = (Rotation.from_rotvec(sent[3:]) * current.inv()).as_rotvec()
    actual_angle = np.linalg.norm(actual)
    assert actual_angle == pytest.approx(
        min(angle, env.config.action_scale[1]), abs=1e-7
    )
    np.testing.assert_allclose(actual / actual_angle, requested / angle, atol=1e-6)


def test_ur_collection_stack_uses_relative_actions_and_euler_observations(
    ur_collection_env,
):
    from rlinf.envs.real.wrappers import build_stack

    raw, made = ur_collection_env
    env = build_stack(raw, {"teleop": "none", "keyboard_reward_wrapper": None})
    observation, _ = env.reset()
    np.testing.assert_allclose(observation["state"]["tcp_pose"], np.zeros(6), atol=1e-6)
    assert env.observation_space.contains(observation)

    control = made["rtde_control"].RTDEControlInterface.instances[-1]
    receive = made["rtde_receive"].RTDEReceiveInterface.instances[-1]
    env.step(np.array([0.2, 0, 0, 0, 0, 0], dtype=np.float32))
    assert control.servo_called.wait(1.0)
    target = next(args[0] for name, args in control.commands if name == "servoL")
    np.testing.assert_allclose(target[:3], [0.4, 0.054, 0.3], atol=1e-6)

    receive.pose = [0.41, 0.07, 0.3, 0, 0, np.pi / 2 + 0.1]
    observation, *_ = env.step(np.zeros(6))
    np.testing.assert_allclose(
        observation["state"]["tcp_pose"], [0.02, -0.01, 0, 0, 0, 0.1], atol=1e-6
    )
    assert env.observation_space.contains(observation)


def test_ur_collection_rejects_a_nonscalar_gripper_before_connecting(monkeypatch):
    from robot_mocks import mocked_sdks

    from rlinf.robotics import EndEffector, UR5eConfig

    monkeypatch.setattr(EndEffector, "_BACKENDS", EndEffector.backends().copy())

    @EndEffector.register("ur_test_gripper")
    class Gripper(EndEffector):
        is_gripper = True
        action_dim = state_dim = 2
        control_mode = "continuous"

        def get_state(self):
            return np.zeros(2)

        def command(self, action):
            return True

    with mocked_sdks() as made:
        hardware = UR5eConfig(
            node_rank=0, robot_ip="192.0.2.40", gripper_type="ur_test_gripper"
        )
        with pytest.raises(ValueError, match="scalar"):
            _ur_collection_env(hardware)
        assert made["rtde_control"].RTDEControlInterface.instances == []
        assert made["rtde_receive"].RTDEReceiveInterface.instances == []


@pytest.mark.parametrize(
    "action", [np.zeros(7), np.full(6, np.nan), np.full(6, np.inf)]
)
def test_ur_collection_rejects_invalid_actions_without_commanding(
    ur_collection_env, action
):
    env, made = ur_collection_env
    control = made["rtde_control"].RTDEControlInterface.instances[-1]
    with pytest.raises(ValueError, match="shape.*finite"):
        env.step(action)
    assert control.commands == []


def _ur_keyboard_eval(env, monkeypatch, keys):
    from rlinf.envs.real.wrappers import build_stack
    from rlinf.envs.real.wrappers.episode import session

    events = iter(keys)
    listener = SimpleNamespace(pop_pressed_keys=lambda: next(events))
    monkeypatch.setattr(session, "KeyboardListener", lambda device: listener)
    return build_stack(
        env,
        {
            "teleop": "none",
            "keyboard_reward_wrapper": "eval_control",
            "auto_reset": True,
            "wait_for_reset_after_outcome": True,
        },
    )


@pytest.mark.parametrize("key", ["b", "c"])
def test_ur_eval_holds_once_at_episode_end(ur_collection_env, monkeypatch, key):
    raw, _ = ur_collection_env
    keys = [["a"], ["a"], [], [key], ["a"], ["a"], []]
    env = _ur_keyboard_eval(raw, monkeypatch, keys)
    send = Mock(wraps=raw.robot.send_action)
    monkeypatch.setattr(raw.robot, "send_action", send)
    step = Mock(wraps=raw.step)
    monkeypatch.setattr(raw, "step", step)
    env.reset()
    step.assert_not_called()
    action = np.array([0.5, 0, 0, 0, 0, 0], dtype=np.float32)
    assert not env.step(action)[2]
    _, _, terminated, _, info = env.step(action)
    assert terminated
    assert info["success"] == (key == "c")
    np.testing.assert_allclose(
        send.call_args.args[0]["arm"]["tcp_pose"], raw.get_tcp_pose()
    )
    # An early A cannot re-arm the remaining actions in this chunk.
    assert env.step(action)[-1]["eval_event"] is None
    assert step.call_count == 2
    assert send.call_count == step.call_count + 1
    env.reset()
    assert env.step(action)[-1]["eval_phase"] == "rec"


def test_ur_dummy_realworld_env_preserves_raw_pose_and_skips_preview(monkeypatch):
    from rlinf.envs.real.env import RealWorldEnv
    from rlinf.envs.real.ur5e import base
    from rlinf.robotics import UR5eConfig

    monkeypatch.setattr(
        base, "VideoPlayer", Mock(side_effect=AssertionError("dummy preview"))
    )
    cfg = OmegaConf.load(
        _ROOT / "examples/embodiment/config/env/realworld_ur5e_collect.yaml"
    )
    cfg.no_gripper = True
    cfg.override_cfg.update(
        {
            "is_dummy": True,
            "enable_camera_player": True,
            "camera_names": {"CAM": "main"},
        }
    )
    hardware = UR5eConfig(node_rank=0, camera_serials=["CAM"], gripper_type="robotiq")
    worker = SimpleNamespace(
        cluster_node_rank=0, rank=0, hardware_infos=[_robot_info(hardware)]
    )
    with closing(RealWorldEnv(cfg, 1, 0, 1, worker)) as env:
        obs, _ = env.reset(seed=123)
        assert obs["states"].shape == (1, 7)
        holds = env.get_hold_actions()
        np.testing.assert_array_equal(holds, np.zeros((1, 6)))
        assert env.step(holds)[0]["states"].shape == (1, 7)


@pytest.mark.parametrize("moving", [False, True])
def test_ur_gripper_reset_failure_only_holds_outstanding_target(monkeypatch, moving):
    from robot_mocks import mocked_sdks

    from rlinf.robotics import UR5eConfig

    with mocked_sdks() as made:
        hardware = UR5eConfig(
            node_rank=0,
            robot_ip="192.0.2.40",
            gripper_type="robotiq",
            end_effector_config={"port": "/dev/mock-gripper"},
        )
        with closing(_ur_collection_env(hardware, open_gripper_on_reset=True)) as env:
            env.step(np.array([0.5 if moving else 0, 0, 0, 0, 0, 0, -1]))
            monkeypatch.setattr(
                env._end_effector,
                "open",
                Mock(side_effect=RuntimeError("gripper fault")),
            )
            control = made["rtde_control"].RTDEControlInterface.instances[-1]
            receive = made["rtde_receive"].RTDEReceiveInterface.instances[-1]
            with pytest.raises(RuntimeError, match="gripper fault"):
                env.reset()
            if moving:
                assert _wait_until(
                    lambda: (
                        control.commands
                        and np.allclose(control.commands[-1][1][0], receive.pose)
                    )
                )
            else:
                assert control.commands == []


def test_ur_interrupted_first_reset_target_holds_measured_pose(
    ur_collection_env, monkeypatch
):
    env, made = ur_collection_env
    control = made["rtde_control"].RTDEControlInterface.instances[-1]
    receive = made["rtde_receive"].RTDEReceiveInterface.instances[-1]
    env.config.reset_ee_pose[0] += 0.05
    send = env.robot.send_action

    def interrupt_after_accept(action):
        send(action)
        assert control.servo_called.wait(1.0)
        raise KeyboardInterrupt

    monkeypatch.setattr(env.robot, "send_action", interrupt_after_accept)
    with pytest.raises(KeyboardInterrupt):
        env.reset()
    assert not np.allclose(control.commands[0][1][0], receive.pose)
    assert _wait_until(lambda: np.allclose(control.commands[-1][1][0], receive.pose))


def test_ur_preview_interrupt_still_disconnects(ur_collection_env, monkeypatch):
    env, made = ur_collection_env
    with monkeypatch.context() as patch:
        patch.setattr(env.camera_player, "stop", Mock(side_effect=KeyboardInterrupt))
        with pytest.raises(KeyboardInterrupt):
            env.close()
    assert not made["rtde_control"].RTDEControlInterface.instances[-1].connected
    assert not made["rtde_receive"].RTDEReceiveInterface.instances[-1].connected


@pytest.mark.parametrize("reset", [False, True], ids=["zero-action", "reset"])
def test_ur_collection_holds_measured_pose_once_after_motion(ur_collection_env, reset):
    env, made = ur_collection_env
    control = made["rtde_control"].RTDEControlInterface.instances[-1]
    receive = made["rtde_receive"].RTDEReceiveInterface.instances[-1]
    env.step(np.array([0.5, 0, 0, 0, 0, 0]))
    assert control.servo_called.wait(1.0)
    expected = np.asarray(receive.pose)

    if reset:
        env.reset()
    else:
        env.step(np.zeros(6))
    assert _wait_until(lambda: np.allclose(control.commands[-1][1][0], expected))

    # A later idle step must not publish a second measured-pose hold.
    receive.pose[0] -= 0.001
    env.step(np.zeros(6))
    control.servo_called.clear()
    assert control.servo_called.wait(1.0)
    np.testing.assert_allclose(control.commands[-1][1][0], expected, atol=1e-7)


@pytest.mark.parametrize(
    "reaches_target,start_x", [(True, 0.4), (True, 0.53), (False, 0.4)]
)
def test_ur_reset_waits_for_the_configured_tcp_pose(
    monkeypatch, reaches_target, start_x
):
    from robot_mocks import mocked_sdks

    with mocked_sdks() as made:
        control_cls = made["rtde_control"].RTDEControlInterface
        receive_cls = made["rtde_receive"].RTDEReceiveInterface
        servo = control_cls.servoL

        def track_target(control, pose, *args):
            measured = receive_cls.instances[-1].pose
            assert np.max(np.abs(np.asarray(pose[:3]) - measured[:3])) <= 0.02 + 1e-7
            result = servo(control, pose, *args)
            if reaches_target:
                receive_cls.instances[-1].pose = list(pose)
            return result

        monkeypatch.setattr(control_cls, "servoL", track_target)
        env = _ur_collection_env(
            reset_ee_pose=[0.42, 0.05, 0.3, 0, 0, np.pi / 2],
            reset_timeout=0.1,
            reset_position_tolerance=0.001,
        )
        receive_cls.instances[-1].pose[0] = start_x
        try:
            if reaches_target:
                observation, _ = env.reset()
                np.testing.assert_allclose(
                    observation["state"]["tcp_pose"][:3], [0.42, 0.05, 0.3]
                )
                assert env.num_steps == 0
            else:
                with pytest.raises(TimeoutError):
                    env.reset()
                expected = receive_cls.instances[-1].pose
                commands = control_cls.instances[-1].commands
                assert _wait_until(
                    lambda: (
                        commands
                        and np.allclose(commands[-1][1][0], expected, atol=1e-7)
                    ),
                    timeout=1.0,
                )
            control = control_cls.instances[-1]
            assert control.servo_called.is_set()
        finally:
            env.close()


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"ee_pose_limit_min": None, "ee_pose_limit_max": None}, "ee_pose_limit"),
        ({"ee_pose_limit_min": [0] * 6, "ee_pose_limit_max": [0] * 6}, "ee_pose_limit"),
        ({"ee_pose_limit_max": [1, float("inf"), 1, 1, 1, 1]}, "ee_pose_limit"),
        ({"reset_ee_pose": None}, "reset_ee_pose"),
        ({"reset_ee_pose": [0.8, 0.05, 0.3, 0, 0, np.pi / 2]}, "reset_ee_pose"),
        ({"action_scale": [0.02, 0.1]}, "action_scale"),
        ({"step_frequency": 0}, "step_frequency"),
        ({"open_gripper_on_reset": "true"}, "open_gripper_on_reset"),
    ],
)
def test_ur_collection_validates_limits_before_opening_hardware(overrides, match):
    from robot_mocks import mocked_sdks

    with mocked_sdks() as made:
        with pytest.raises(ValueError, match=match):
            _ur_collection_env(**overrides)
        assert made["rtde_control"].RTDEControlInterface.instances == []
        assert made["rtde_receive"].RTDEReceiveInterface.instances == []


def test_ur_eval_starts_with_current_cropped_rgb_frame(monkeypatch):
    from robot_mocks import mocked_sdks

    from rlinf.robotics import UR5eConfig

    with mocked_sdks() as made:
        frame = np.full((48, 64, 3), [5, 17, 31], dtype=np.uint8)
        sdk = made["pyorbbecsdk"]
        read_frames = sdk.Pipeline.wait_for_frames

        def frames_with_crop(pipeline, timeout_ms):
            frames = read_frames(pipeline, timeout_ms)
            frames.get_color_frame().data = frame.copy()
            return frames

        monkeypatch.setattr(sdk.Pipeline, "wait_for_frames", frames_with_crop)
        hardware = UR5eConfig(
            node_rank=0,
            robot_ip="192.0.2.40",
            camera_serials=["MOCK0001"],
            camera_type="orbbec",
            camera_resolution=(64, 48),
        )
        env = _ur_collection_env(
            hardware,
            camera_names={"MOCK0001": "main"},
            camera_crop_regions={"MOCK0001": [0.25, 0.25, 0.75, 0.75]},
            image_size=[16, 20],
        )

        def presses():
            yield []  # The scene changes while the operator waits to start.
            frame[12:36, 16:48] = [32, 96, 192]
            assert _wait_until(lambda: env.observe()["frames"]["main"][0, 0, 0] == 192)
            yield ["a"]

        with closing(_ur_keyboard_eval(env, monkeypatch, presses())) as wrapped:
            observation, _ = wrapped.reset()
            frames = observation["frames"]
            assert set(frames) == {"main"}
            assert frames["main"].shape == (16, 20, 3)
            np.testing.assert_array_equal(
                frames["main"], np.broadcast_to([192, 96, 32], (16, 20, 3))
            )
            assert wrapped.observation_space.contains(observation)
            assert set(observation) == {"state", "frames"}


def test_ur_collection_camera_open_failure_closes_the_arm(monkeypatch):
    from robot_mocks import mocked_sdks

    from rlinf.robotics import UR5eConfig

    with mocked_sdks() as made:
        made["pyorbbecsdk"].fail_start = True
        monkeypatch.setattr(
            "rlinf.envs.real.ur5e.base.VideoPlayer.stop",
            Mock(side_effect=RuntimeError("preview cleanup failed")),
        )
        hardware = UR5eConfig(
            node_rank=0,
            robot_ip="192.0.2.40",
            camera_serials=["MOCK0001"],
            camera_type="orbbec",
        )
        with pytest.raises(RuntimeError, match="pipeline start failed"):
            _ur_collection_env(hardware)
        control = made["rtde_control"].RTDEControlInterface.instances[-1]
        receive = made["rtde_receive"].RTDEReceiveInterface.instances[-1]
        assert not control.connected
        assert not receive.connected


@pytest.mark.parametrize("open_gripper_on_reset", [False, True])
def test_ur_collection_binary_gripper_buttons_and_reset(
    open_gripper_on_reset, monkeypatch
):
    from robot_mocks import mocked_sdks

    from rlinf.robotics import UR5eConfig

    with mocked_sdks() as made:
        hardware = UR5eConfig(
            node_rank=0,
            robot_ip="192.0.2.40",
            gripper_type="robotiq",
            gripper_connection="/dev/mock-ur-gripper",
            end_effector_config={"max_width": 0.085},
        )
        env = _ur_collection_env(hardware, open_gripper_on_reset=open_gripper_on_reset)
        try:
            initial, _ = env.reset()
            assert env.action_space.shape == (7,)
            assert initial["state"]["gripper_position"][0] == pytest.approx(0.085)
            closed, *_ = env.step(np.array([0, 0, 0, 0, 0, 0, -1]))
            assert closed["state"]["gripper_position"][0] == pytest.approx(0.0)
            assert not env.get_gripper_open()
            idle, *_ = env.step(np.zeros(7))
            control = made["rtde_control"].RTDEControlInterface.instances[-1]
            receive = made["rtde_receive"].RTDEReceiveInterface.instances[-1]
            assert control.commands == []
            receive.pose[0] -= 0.01
            servo = control.servoL
            gripper_at_motion = []

            def track_reset(pose, *args):
                gripper_at_motion.append(env.get_gripper_open())
                result = servo(pose, *args)
                receive.pose = list(pose)
                return result

            monkeypatch.setattr(control, "servoL", track_reset)
            reset, _ = env.reset()
            assert idle["state"]["gripper_position"][0] == pytest.approx(0.0)
            assert reset["state"]["gripper_position"][0] == pytest.approx(
                0.085 if open_gripper_on_reset else 0.0
            )
            assert env.get_gripper_open() == open_gripper_on_reset
            assert gripper_at_motion[0] == open_gripper_on_reset
            opened, *_ = env.step(np.array([0, 0, 0, 0, 0, 0, 1]))
            assert opened["state"]["gripper_position"][0] == pytest.approx(0.085)
        finally:
            env.close()
