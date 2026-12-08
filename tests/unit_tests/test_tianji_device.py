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

"""Exercise the native station lifetime without opening USB or controller endpoints."""

import threading

import numpy as np

import pytest
from rlinf.robotics.parts import claims
from rlinf.robotics.parts.tianji import device


@pytest.fixture
def station(monkeypatch, tmp_path):
    calls = []
    state = {"frames": 0, "fault": False, "rejected": {}, "target": [0.05, 0.05]}

    class Arm:
        def __init__(self, root, profile):
            assert root.endswith("/arm_sdk")

        def open(self):
            calls.append("open arm")

        def read(self):
            state["frames"] += 1
            n = state["frames"]
            return {
                "pose": np.full(12, n * 0.001),
                "q": np.zeros(14),
                "frames": (n, n),
                "physical_feedback": (True, True),
                "low_speed": (1, 1),
                "states": (0, 0),
                "errors": (7, 7) if state["fault"] else (0, 0),
            }

        def stationary_idle_joints(self):
            sample = self.read()
            if any(sample["errors"]):
                raise RuntimeError(
                    f"states={sample['states']}, errors={sample['errors']}"
                )
            return sample["q"]

        def enable(self, *, planned_start, stop):
            assert not stop.is_set()
            state["enable_start"] = planned_start
            calls.append("enable")

        def command(self, poses, *, tracking=None):
            state["tracking"] = tracking
            calls.append(("pose", poses.copy()))
            return state["rejected"]

        def commanded_world_pose(self, side):
            return np.full(6, 0.13 + side)

        def idle(self):
            pass

        def close(self):
            calls.append("release arm")

    class Fingers:
        def __init__(self, root, profile):
            assert root.endswith("/das_sdk")
            state["target"] = [
                profile["fingers"][s]["startup_distance_m"] for s in ("left", "right")
            ]

        def open(self):
            calls.append("open fingers")

        def read(self):
            image = np.zeros((240, 320, 3), np.uint8)
            return {
                "grips": np.array([0, 0.051]),
                "targets": np.array(state["target"]),
                "images": {s + "_wrist_view": image for s in ("left", "right")},
            }

        def command(self, grips):
            state["target"] = np.array(grips, copy=True)
            calls.append("grips")

        def close(self):
            calls.append("release fingers")

    monkeypatch.setattr(device, "NativeArm", Arm)
    monkeypatch.setattr(device, "NativeFingers", Fingers)
    monkeypatch.setattr(device, "require_sdk_port", lambda: None)
    monkeypatch.setattr(device, "require_das_devices", lambda profile: None)
    monkeypatch.setattr(claims, "_CLAIM_DIR", str(tmp_path / "claims"))

    def make(**options):
        return device.TianjiDevice(
            str(tmp_path),
            enable_hardware=True,
            confirmed_estop=True,
            confirmed_joint_mapping=True,
            confirmed_robot_model="CCS-680",
            **options,
        )

    return make, calls, state


def test_feedback_and_consecutive_commands(station):
    make, calls, state = station
    robot = make()
    robot.connect()
    try:
        before = robot.get_observation()
        assert before["state"][6] == 0
        assert before["gripper_targets"][0] == pytest.approx(0.05)
        with pytest.raises(RuntimeError, match="already holds"):
            make().connect()
        for k in range(3):
            target = np.arange(14, dtype=np.float32) + k
            target[6::7] = [0.02, 0.07]
            returned = robot.send_action({"arms": target})
            after = robot.get_observation()
            np.testing.assert_array_equal(returned["arms"], target)
            assert after["state"][0] > before["state"][0]
            assert after["state"][0] != target[0]
            np.testing.assert_array_equal(after["gripper_targets"], target[6::7])
            np.testing.assert_array_equal(
                [v[1] for v in calls if isinstance(v, tuple)][-1],
                target.reshape(2, 7)[:, :6].ravel(),
            )
            before = after
        state["rejected"] = {"right": "joint step"}
        with pytest.raises(ValueError, match="right"):
            robot.send_action({"arms": target})
        assert calls.count("grips") == 3
    finally:
        robot.disconnect()
    assert calls[-2:] == ["release arm", "release fingers"]
    assert not any(t.name == "Tianji control" for t in threading.enumerate())


def test_failure_before_actuation_and_validation(station):
    make, calls, state = station
    obj = make()
    obj.profile["confirmed_estop"] = False
    with pytest.raises(PermissionError):
        obj.connect()
    assert not calls
    state["fault"] = True
    with pytest.raises(RuntimeError, match="states=.*errors="):
        make().connect()
    assert "open fingers" not in calls and "enable" not in calls
    for target in (np.zeros(13), np.full(14, np.nan), np.full(14, -1.0)):
        with pytest.raises(ValueError):
            make().send_action({"arms": target})


def test_xrobotoolkit_openxr_frame_roundtrip():
    import json

    from toolkits.realworld_check.publish_tianji_pico import decode_frame

    left = {
        "pose": "1,2,3,0,0,0,1",
        "grip": 0.95,
        "trigger": 0.10,
        "axisY": 0.5,
        "primaryButton": True,
        "secondaryButton": False,
    }
    right = {
        "pose": "4,5,6,0,0,1,0",
        "grip": 0,
        "trigger": 0.75,
        "axisY": -1,
        "axisX": 0.25,
        "primaryButton": False,
        "secondaryButton": True,
    }
    state = {
        "timeStampNs": "1000000001",
        "Head": {"pose": "0,1,0,0,0,0,1"},
        "Controller": {"left": left, "right": right},
    }

    def decode():
        return decode_frame(json.dumps({"value": json.dumps(state)}).encode())

    result = decode()
    assert result["timestamp_ns"] == 1_000_000_001
    assert result["headset_pose"] == [0, 1, 0, 0, 0, 0, 1]
    assert result["left_controller"] == {
        "position": [1, 2, 3],
        "orientation": [0, 0, 0, 1],
        "grip": 0.95,
        "trigger": 0.10,
        "axis": [0, 0.5],
    }
    assert result["right_controller"] == {
        "position": [4, 5, 6],
        "orientation": [0, 0, 1, 0],
        "grip": 0,
        "trigger": 0.75,
        "axis": [0.25, -1],
    }
    assert result["buttons"] == {"A": False, "B": True, "X": True, "Y": False}
    for name, invalid in (
        ("axisY", float("nan")),
        ("grip", 1.1),
        ("secondaryButton", "false"),
        ("pose", "1,2,3,0,0,0,0"),
    ):
        good = left[name]
        left[name] = invalid
        with pytest.raises(ValueError):
            decode()
        left[name] = good


def test_pico_timestamped_reader_discards_replays_and_rearms_buttons(monkeypatch):
    from rlinf.robotics.parts.transports.pico import PicoExpert

    monkeypatch.setattr(PicoExpert, "start", lambda self: None)
    receiver = PicoExpert(require_timestamp=True, max_stale_s=0.2)
    now = [100.0]
    receiver._clock = lambda: now[0]

    def feed(stamp, button):
        receiver._accept_packet({"timestamp_ns": stamp, "buttons": {"X": button}})

    feed(None, True)
    assert receiver.get_packet() is None
    feed(5, True)
    assert receiver.pop_button_presses() == []
    feed(6, False)
    feed(7, True)
    assert receiver.pop_button_presses() == ["X"]
    feed(7, False)
    feed(4, False)
    assert receiver.get_packet()["buttons"]["X"]
    now[0] += 0.3
    feed(7, False)
    assert receiver.get_packet() is None
    feed(8, True)
    assert receiver.get_packet()["stream_epoch"] == 2
    assert receiver.pop_button_presses() == []


def test_manual_rejection_keeps_other_jaw_and_records_joint_hold(station):
    make, calls, state = station
    robot = make()
    robot.connect()
    try:
        target = np.zeros(14, np.float32)
        target[6::7] = [0.02, 0.08]
        state["rejected"] = {"right": "unreachable"}
        reply = robot.send_action({"arms": target, "tracking": (False, True)})
        assert state["tracking"] == (False, True)
        assert reply["ik_rejections"] == state["rejected"]
        np.testing.assert_allclose(reply["arms"][:6], 0.13)
        np.testing.assert_allclose(reply["arms"][7:13], 1.13)
        np.testing.assert_array_equal(
            robot.get_observation()["gripper_targets"], target[6::7]
        )
        assert calls.count("grips") == 1
    finally:
        robot.disconnect()


def test_pico_release_captures_measured_joints_once(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from rlinf.robotics.parts.tianji import arm
    from rlinf.robotics.parts.tianji._types import IkResult

    solves, sends = [], []

    def ik(side, transform, reference):
        solves.append(side)
        return IkResult(True, reference + 0.005, None)

    monkeypatch.setattr(
        arm, "MarvinKinematics", lambda cfg: SimpleNamespace(ik_world=ik)
    )
    hardware = arm.NativeArm(
        str(tmp_path), dict(device.load_profile(None), nsp_mode="off")
    )
    measured = np.linspace(-0.01, 0.02, 14)
    hardware._sdk = SimpleNamespace(send_joint_command=lambda q: sends.append(q.copy()))
    hardware._enabled = True
    hardware._q_previous = np.zeros(14)
    monkeypatch.setattr(
        hardware, "_sample", lambda: (SimpleNamespace(q_rad=measured), (True, True))
    )
    hardware.command(np.zeros(12), tracking=(False, True))
    frozen = measured[:7].copy()
    np.testing.assert_array_equal(sends[-1][:7], frozen)
    measured[:] += 0.01
    hardware.command(np.zeros(12), tracking=(False, False))
    np.testing.assert_array_equal(sends[-1][:7], frozen)
    np.testing.assert_array_equal(sends[-1][7:], measured[7:])
    hardware.command(np.zeros(12), tracking=(True, False))
    assert solves == [1, 0]
    np.testing.assert_allclose(sends[-1][:7], measured[:7] + 0.005)


def test_front_plan_checks_each_arm_and_the_whole_interpolated_path(monkeypatch):
    from types import SimpleNamespace

    from rlinf.robotics.parts.tianji.front_home import _REAR, FRONT, FrontHome

    def fk(side, joints):
        transform = np.eye(4)
        transform[:3, 3] = joints[:3]
        return transform

    geometry = object.__new__(FrontHome)
    checks = []

    def check(q):
        checks.append(q.copy())

    monkeypatch.setattr(geometry, "check", check)
    kin = SimpleNamespace(fk_world=fk)
    start = FRONT.copy()
    start[0] -= np.deg2rad(20)
    path = geometry.plan(kin, start, 0.02, threading.Event())
    np.testing.assert_allclose(path[0], start)
    np.testing.assert_allclose(path[-1], FRONT)
    np.testing.assert_array_equal(checks[1:], path)
    assert np.max(np.abs(np.diff(np.rad2deg(path), axis=0))) <= 8 * 0.02

    for side in range(2):
        mixed = FRONT.reshape(2, 7).copy()
        mixed[side] = _REAR.reshape(2, 7)[side]
        with pytest.raises(RuntimeError, match="not in the front workspace"):
            geometry.plan(kin, mixed.ravel(), 0.02, threading.Event())

    def obstructed(q):
        if abs(q[0] - (FRONT[0] + start[0]) / 2) < np.deg2rad(1):
            raise RuntimeError("intermediate obstacle")

    monkeypatch.setattr(geometry, "check", obstructed)
    with pytest.raises(RuntimeError, match="intermediate obstacle"):
        geometry.plan(kin, start, 0.02, threading.Event())


@pytest.mark.parametrize("failure", [None, "enable", "home", "feedback"])
def test_post_front_reset_observation_gate(station, monkeypatch, failure):
    import time
    from unittest.mock import Mock

    make, _, state = station
    robot = make(startup_front_model="test-model", post_front_reset_delay_s=3.0)
    events = {}
    read = device.NativeArm.read
    publish = device._Session._publish

    def enable(self, *, planned_start, stop):
        if failure == "enable":
            raise RuntimeError("enable failed")

    def home(self, geometry, path, stop):
        if failure == "home":
            raise RuntimeError("home failed")
        events["home"] = time.monotonic()

    def log_reset(message):
        assert message == "already reset"
        assert "home" in events
        assert "logged" not in events
        events["logged"] = time.monotonic()
        events["frames_at_log"] = state["frames"]

    def read_arm(self):
        if failure == "feedback" and "logged" in events:
            raise RuntimeError("feedback failed")
        return read(self)

    def record_publish(self, arms, fingers):
        if "published" not in events:
            events["published"] = time.monotonic()
            events["frames_at_publish"] = state["frames"]
        publish(self, arms, fingers)

    monkeypatch.setattr(device, "FrontHome", Mock())
    monkeypatch.setattr(device.NativeArm, "kinematics", object(), raising=False)
    monkeypatch.setattr(device.NativeArm, "enable", enable)
    monkeypatch.setattr(device.NativeArm, "move_to_front", home, raising=False)
    monkeypatch.setattr(device.NativeArm, "read", read_arm)
    monkeypatch.setattr(device, "get_logger", lambda: Mock(info=log_reset))
    monkeypatch.setattr(device._Session, "_publish", record_publish)

    if failure:
        with pytest.raises(RuntimeError, match=f"{failure} failed"):
            robot.connect()
        assert "published" not in events
        assert ("logged" in events) == (failure == "feedback")
        return

    robot.connect()
    try:
        assert robot.get_observation()["state"].shape == (14,)
        assert events["published"] - events["logged"] >= 3.0
        assert events["frames_at_publish"] > events["frames_at_log"] + 1
    finally:
        robot.disconnect()


@pytest.mark.parametrize("front_aperture", [None, 0.10])
def test_front_home_precedes_pico_and_runs_once_per_connection(
    station, monkeypatch, front_aperture
):
    make, calls, state = station
    robot = make(front_gripper_aperture_m=front_aperture)
    robot.profile["startup_front_model"] = "test-model"
    path = np.zeros((2, 14))

    class Geometry:
        def __init__(self, model):
            assert model == "test-model"

        def plan(self, kin, start, period, stop):
            calls.append("check path")
            if state.get("rear"):
                raise RuntimeError("right arm is not in the front workspace")
            return path

    def home(self, geometry, checked, stop):
        assert checked is path
        calls.append("arrived")

    monkeypatch.setattr(device, "FrontHome", Geometry)
    monkeypatch.setattr(device.NativeArm, "kinematics", object(), raising=False)
    monkeypatch.setattr(device.NativeArm, "move_to_front", home, raising=False)
    robot.connect()
    try:
        np.testing.assert_allclose(
            robot.get_observation()["gripper_targets"],
            0.05 if front_aperture is None else front_aperture,
        )
        target = robot.get_observation()["state"]
        target[6::7] = 0.0
        robot.send_action({"arms": target})
        assert calls[:5] == [
            "open arm",
            "check path",
            "open fingers",
            "enable",
            "arrived",
        ]
        np.testing.assert_array_equal(state["enable_start"], path[0])
        assert calls.count("arrived") == 1

        def manual_return(self, geometry, stop):
            assert isinstance(geometry, Geometry)
            calls.append(("manual return", threading.current_thread().name))
            return not state.get("refused", False)

        monkeypatch.setattr(
            device.NativeArm, "return_to_front", manual_return, raising=False
        )
        before = list(calls)
        robot.return_to_front()
        expected = [("manual return", "Tianji control")]
        if front_aperture is not None:
            expected.append("grips")
        assert calls == before + expected
        np.testing.assert_allclose(
            robot.get_observation()["gripper_targets"], front_aperture or 0.0
        )
        robot.send_action({"arms": target})
        state["refused"] = True
        robot.return_to_front()
        np.testing.assert_allclose(robot.get_observation()["gripper_targets"], 0.0)
    finally:
        robot.disconnect()
    calls.clear()
    state["rear"] = True
    with pytest.raises(RuntimeError, match="not in the front workspace"):
        robot.connect()
    assert calls == ["open arm", "check path", "release arm", "release fingers"]


@pytest.mark.parametrize(
    "scenario",
    [
        "arrive",
        "stalled",
        "clearance",
        "stale",
        "fault",
        "cancel",
        "slow",
        "drift",
        "manual",
        "manual_refused",
    ],
)
def test_front_home_advances_on_feedback_and_settles(monkeypatch, tmp_path, scenario):
    from types import SimpleNamespace

    from rlinf.robotics.parts.tianji import arm
    from rlinf.robotics.parts.tianji._types import ArmFeedback
    from rlinf.robotics.parts.tianji.front_home import FRONT

    clock = [0.0]
    stop = threading.Event()

    def wait(dt):
        clock[0] += max(dt, 0.00001)
        if scenario == "cancel" and clock[0] >= 0.08:
            stop.set()
        return stop.is_set()

    monkeypatch.setattr(stop, "wait", wait)
    monkeypatch.setattr(arm, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(arm, "MarvinKinematics", lambda cfg: None)
    station_arm = arm.NativeArm(str(tmp_path), device.load_profile(None))
    start = FRONT.copy()
    start[0] -= np.deg2rad(8)
    path = np.linspace(start, FRONT, 101)
    goal = start.copy()
    counts = [0]
    sent = []
    checks = []

    def read():
        counts[0] += 1
        idx = counts[0]
        q = start.copy() if scenario == "stalled" else goal.copy()
        if scenario == "drift":
            q[0] += np.deg2rad(1)
        frame = 1 if scenario == "stale" else idx
        state = ArmFeedback(
            q,
            np.zeros(14),
            (frame, idx),
            (3, 3),
            (7 if scenario == "fault" and idx > 4 else 0, 0),
            (scenario != "slow", True),
        )
        return state, (True, True)

    def send(q):
        goal[:] = q
        sent.append(q.copy())

    def check(q):
        checks.append(q.copy())
        if scenario == "clearance":
            raise RuntimeError("insufficient clearance")

    station_arm._sdk = SimpleNamespace(read_snapshot=read, send_joint_command=send)
    station_arm._enabled = True
    station_arm._q_previous = start.copy()
    geometry = SimpleNamespace(check=check)
    if scenario.startswith("manual"):
        held = []

        def hold(q):
            assert clock[0] >= 0.25
            held.append(q.copy())

        def plan(kinematics, q, period, cancel):
            np.testing.assert_array_equal(q, start)
            if scenario == "manual_refused":
                raise ValueError("test clearance")
            return path

        geometry.plan = plan
        station_arm._sdk.hold = hold
        station_arm._q_previous[0] += np.deg2rad(0.8)
        assert station_arm.return_to_front(geometry, stop) is (
            scenario != "manual_refused"
        )
        np.testing.assert_allclose(held, [start])
        if scenario == "manual_refused":
            assert not sent
        else:
            np.testing.assert_allclose(sent, path)
        return
    if scenario == "arrive":
        station_arm.move_to_front(geometry, path, stop)
        np.testing.assert_allclose(sent, path)
        np.testing.assert_allclose(station_arm._q_previous, FRONT)
        assert len(checks) >= len(sent) + 12
        return
    with pytest.raises(
        (RuntimeError, InterruptedError, TimeoutError),
        match={
            "stalled": "tracking error",
            "clearance": "clearance",
            "stale": "Stale",
            "fault": "active feedback invalid",
            "cancel": "cancelled",
            "slow": r"not reached and stationary.*low_speed=\(False, True\)",
            "drift": "tracking error",
        }[scenario],
    ):
        station_arm.move_to_front(geometry, path, stop)
    if scenario != "slow":
        assert len(sent) < len(path)


def test_front_home_right_elbow_mesh_clearance(monkeypatch):
    """Accept the reported stock-shell pose and reject a verified 10 mm gap."""
    import os

    from rlinf.robotics.parts.tianji.front_home import FRONT, FrontHome

    model_path = os.environ.get("TIANJI_TEST_STATION_MODEL")
    if not model_path:
        pytest.skip("requires the CCS-680 station collision meshes")
    home = FrontHome(model_path)
    model, data = home.model, home.data
    joints = FRONT.copy()
    joints[7:] = np.deg2rad([-116.09, -63.60, 83.34, -137.87, -85.93, 12.30, 78.23])
    home.check(joints)
    a, b = home._elbow_sections
    hull_gap = home.mj.mj_geomDistance(model, data, a, b, 0.016, None)
    assert 0.0119 < hull_gap < 0.0121

    def world_vertices(geom):
        mesh = model.geom_dataid[geom]
        first = model.mesh_vertadr[mesh]
        local = model.mesh_vert[first : first + model.mesh_vertnum[mesh]]
        return local @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]

    # Parallel support planes give a known gap when their extreme vertices align.
    left, right = world_vertices(a), world_vertices(b)
    outer, inner = left[:, 0].argmax(), right[:, 0].argmin()
    offset = left[outer] + [0.010, 0.0, 0.0] - right[inner]
    child = model.geom_bodyid[b]
    parent = model.body_parentid[child]
    model.body_pos[child] += data.xmat[parent].reshape(3, 3).T @ offset
    home.mj.mj_forward(model, data)
    gap = np.linalg.norm(world_vertices(a)[outer] - world_vertices(b)[inner])
    assert gap == pytest.approx(0.010)
    # Isolate this synthetic pair from the rest of the relocated right arm.
    monkeypatch.setattr(home, "pairs", [(a, b)])
    monkeypatch.setattr(home, "clearances", [0.015])
    with pytest.raises(RuntimeError, match="Link3_R / Link5_R clearance 10.0 mm"):
        home.check(joints)


@pytest.mark.parametrize(
    "scenario",
    [
        "idle",
        "release",
        "cancel",
        "alarm",
        "mixed",
        "other_impedance",
        "moving",
        "lost_feedback",
        "stale",
        "drift",
        "late_alarm",
        "bad_readback",
        "settles_after_idle",
        "moving_after_idle",
        "disabled",
    ],
)
def test_preflight_releases_only_verified_stationary_hold(
    monkeypatch, tmp_path, scenario
):
    from types import SimpleNamespace

    from rlinf.robotics.parts.tianji import arm
    from rlinf.robotics.parts.tianji._types import ArmFeedback

    monkeypatch.setattr(arm, "MarvinKinematics", lambda _: None)
    profile = device.load_profile(None)
    profile.update(
        enable_hardware=scenario != "disabled",
        confirmed_estop=True,
        confirmed_joint_mapping=True,
        confirmed_robot_model="CCS-680",
    )
    native = arm.NativeArm(str(tmp_path), profile)
    clock = [0.1]
    flags = {"prompts": 0, "idle_commands": 0, "sample": 0}

    def sleep(dt):
        clock[0] += dt

    monkeypatch.setattr(
        arm, "time", SimpleNamespace(monotonic=lambda: clock[0], sleep=sleep)
    )

    def read():
        flags["sample"] += 1
        idle = scenario == "idle" or (
            flags["idle_commands"] and scenario != "bad_readback"
        )
        mode = (0, 0) if idle else (3, 3)
        if scenario == "mixed":
            mode = (0, 3)
        alarm = scenario == "alarm" or (scenario == "late_alarm" and flags["prompts"])
        q = np.zeros(14)
        if scenario == "drift" and flags["prompts"]:
            q[2] = np.deg2rad(1)
        n = flags["sample"]
        if scenario == "stale" and flags["prompts"]:
            n = 2
        moving = scenario == "moving" or (
            idle
            and (
                scenario == "moving_after_idle"
                or (scenario == "settles_after_idle" and clock[0] < 0.9)
            )
        )
        fb = ArmFeedback(
            q,
            np.full(14, 0.1 if moving else 0.0),
            (n, n),
            mode,
            (7 if alarm else 0, 0),
            (True, True),
        )
        return fb, (scenario != "lost_feedback", True)

    def confirm():
        flags["prompts"] += 1
        return scenario != "cancel"

    def verify(timeout, *, require_impedance):
        assert require_impedance and timeout > 0
        if scenario == "other_impedance":
            raise RuntimeError("unexpected impedance type")

    def set_idle():
        flags["idle_commands"] += 1
        assert flags["idle_commands"] == 1

    native._sdk = SimpleNamespace(
        read_snapshot=read, set_idle=set_idle, wait_for_startup_feedback=verify
    )
    if scenario in ("idle", "release", "settles_after_idle"):
        assert native.prepare_collection_idle(confirm) == (scenario != "idle")
    else:
        with pytest.raises((RuntimeError, TimeoutError, PermissionError)):
            native.prepare_collection_idle(confirm)
    assert flags["idle_commands"] == int(
        scenario
        in ("release", "bad_readback", "settles_after_idle", "moving_after_idle")
    )
    assert flags["prompts"] == int(
        scenario
        in (
            "release",
            "bad_readback",
            "cancel",
            "stale",
            "drift",
            "late_alarm",
            "settles_after_idle",
            "moving_after_idle",
        )
    )


@pytest.mark.parametrize("missing", ["collection_start_tcp", "startup_front_model"])
def test_pi0_requires_collection_reset_before_hardware_build(monkeypatch, missing):
    from unittest.mock import Mock

    from rlinf.envs.real.tianji import tcp

    cfg = tcp.TianjiConfig(
        node_rank=0,
        startup_front_model="model.xml",
        collection_start_tcp=[[0.0] * 6, [0.0] * 6],
        front_gripper_aperture_m=0.1,
        post_front_reset_delay_s=3.0,
    )
    setattr(cfg, missing, None)
    monkeypatch.setattr(tcp, "get_hardware_config", lambda *args, **kwargs: cfg)
    build = Mock(side_effect=AssertionError("hardware must not open"))
    monkeypatch.setattr(tcp.TianjiRobot, "build", build)
    with pytest.raises((ValueError, RuntimeError), match="(?i)collection|start|front"):
        tcp.TianjiTCPEnv({"is_dummy": False, "require_collection_start": True})
    build.assert_not_called()


def test_pi0_episode_reuses_startup_then_returns_after_policy_action(monkeypatch):
    from unittest.mock import Mock

    from rlinf.envs.real.tianji import tcp

    reference = [[0.0] * 6, [0.0] * 6]
    cfg = tcp.TianjiConfig(
        node_rank=0,
        startup_front_model="model.xml",
        collection_start_tcp=reference,
        front_gripper_aperture_m=0.1,
        post_front_reset_delay_s=3.0,
    )
    monkeypatch.setattr(tcp, "get_hardware_config", lambda *args, **kwargs: cfg)
    image = np.zeros(tcp._IMAGE_SHAPE, np.uint8)
    snapshot = {
        "state": np.zeros(14, np.float32),
        "joint_state": np.zeros(14, np.float32),
        "gripper_targets": np.zeros(2, np.float32),
        **dict.fromkeys(tcp._WRISTS, image),
    }
    station = Mock()
    station.observation_features = {
        name: {"shape": image.shape} for name in tcp._WRISTS
    }
    station.get_observation.return_value = snapshot

    def verified():
        state = np.zeros(14, np.float32)
        state[0] = 0.001 * station.get_collection_start_observation.call_count
        return {**snapshot, "state": state}

    station.get_collection_start_observation.side_effect = verified
    station.send_action.side_effect = lambda command: {"arms": command["arms"]}
    owner = Mock()
    owner.child.return_value = station
    monkeypatch.setattr(tcp.TianjiRobot, "build", lambda _: owner)

    env = tcp.TianjiTCPEnv({"is_dummy": False, "require_collection_start": True})
    try:
        for n in (1, 2):
            obs, _ = env.reset()
            assert obs["state"]["tcp_gripper_pose"][0] == pytest.approx(n * 0.001)
        station.return_to_front.assert_not_called()
        station.send_action.assert_not_called()
        station.get_observation.assert_not_called()

        env.step(snapshot["state"].copy())
        obs, _ = env.reset()
        station.return_to_front.assert_called_once()
        assert obs["state"]["tcp_gripper_pose"][0] == pytest.approx(0.003)
        env.reset()
        station.return_to_front.assert_called_once()

        station.get_collection_start_observation.side_effect = RuntimeError("drifted")
        with pytest.raises(RuntimeError, match="drifted"):
            env.reset()
        assert station.get_observation.call_count == 1  # The ordinary step observation.
    finally:
        env.close()


@pytest.mark.parametrize("failure", ["calibration", "arrival", "settling", "feedback"])
def test_pi0_rejects_invalid_home_before_publishing(station, monkeypatch, failure):
    from types import SimpleNamespace
    from unittest.mock import Mock

    make, calls, state = station
    robot = make(
        startup_front_model="model.xml",
        front_gripper_aperture_m=0.1,
        post_front_reset_delay_s=3.0,
        collection_start_tcp=[[0.0] * 6, [0.0] * 6],
    )
    transform = np.eye(4)
    if failure == "calibration":
        transform[0, 3] = 0.08
    kin = SimpleNamespace(fk_world=lambda i, q: transform.copy())
    plan = Mock()
    plan.plan.return_value = np.zeros((2, 14))
    monkeypatch.setattr(device, "FrontHome", lambda _: plan)
    monkeypatch.setattr(device.NativeArm, "kinematics", kin, raising=False)
    monkeypatch.setattr(
        device.NativeArm,
        "move_to_front",
        lambda *args: calls.append("arrived"),
        raising=False,
    )
    original_read = device.NativeArm.read

    def sample(self):
        data = original_read(self)
        data["pose"] = np.zeros(12)
        if "arrived" in calls and failure == "arrival":
            data["pose"][7] = 0.12
        if "logged" in calls:
            if failure == "feedback":
                raise RuntimeError("lost mock feedback")
            if failure == "settling":
                data["pose"][7] = 0.12
        return data

    def record(message, *args):
        if "already reset" in message:
            calls.append("logged")

    monkeypatch.setattr(device.NativeArm, "read", sample)
    monkeypatch.setattr(device, "get_logger", lambda: Mock(info=record))
    publish = Mock()
    monkeypatch.setattr(device._Session, "_publish", publish)
    with pytest.raises((RuntimeError, ValueError)):
        robot.connect()
    publish.assert_not_called()
    if failure == "calibration":
        assert "enable" not in calls and "open fingers" not in calls
    assert ("logged" in calls) == (failure in ("settling", "feedback"))
    assert calls[-2:] == ["release arm", "release fingers"]


@pytest.mark.parametrize("incorrect", [None, "left_pose", "right_target"])
def test_collection_observation_is_the_verified_snapshot(
    station, monkeypatch, incorrect
):
    from unittest.mock import Mock

    make, _, _ = station
    robot = make(
        startup_front_model="model.xml",
        collection_start_tcp=[[0.0] * 6, [0.0] * 6],
        front_gripper_aperture_m=0.1,
    )
    state = np.zeros(14, np.float32)
    state[13] = 0.09999
    targets = np.full(2, 0.1, dtype=np.float32)
    if incorrect == "left_pose":
        state[1] = 0.12
    elif incorrect == "right_target":
        targets[1] = 0.05
    snapshot = {"state": state, "gripper_targets": targets}
    read = Mock(side_effect=[snapshot])
    monkeypatch.setattr(robot, "get_observation", read)
    if incorrect:
        with pytest.raises(RuntimeError):
            robot.get_collection_start_observation()
    else:
        assert robot.get_collection_start_observation() is snapshot
        assert snapshot["state"][6] == 0.0  # Measured separately from its command.
    read.assert_called_once_with()


@pytest.mark.parametrize("arrived", [True, False])
def test_collection_return_must_confirm_arrival(station, monkeypatch, arrived):
    from types import SimpleNamespace
    from unittest.mock import Mock

    make, calls, _ = station
    reference = np.zeros((2, 6))
    robot = make(
        startup_front_model="model.xml",
        collection_start_tcp=reference.tolist(),
        front_gripper_aperture_m=0.1,
    )
    plan = Mock()
    plan.plan.return_value = np.zeros((2, 14))
    kin = SimpleNamespace(fk_world=lambda i, q: np.eye(4))
    monkeypatch.setattr(device, "FrontHome", lambda _: plan)
    monkeypatch.setattr(device.NativeArm, "kinematics", kin, raising=False)
    monkeypatch.setattr(
        device.NativeArm, "move_to_front", lambda *args: None, raising=False
    )
    monkeypatch.setattr(
        device.NativeArm, "return_to_front", lambda *args: arrived, raising=False
    )
    original_read = device.NativeArm.read
    monkeypatch.setattr(
        device.NativeArm,
        "read",
        lambda self: {**original_read(self), "pose": reference.ravel()},
    )

    robot.connect()
    if arrived:
        try:
            robot.return_to_front()
            obs = robot.get_collection_start_observation()
            np.testing.assert_allclose(obs["gripper_targets"], np.full(2, 0.1))
            assert calls.count("grips") == 1
        finally:
            robot.disconnect()
    else:
        with pytest.raises(RuntimeError, match="return was refused"):
            robot.return_to_front()
        with pytest.raises(RuntimeError, match="session failed"):
            robot.get_collection_start_observation()
        with pytest.raises(RuntimeError, match="session failed"):
            robot.disconnect()
        assert "grips" not in calls


@pytest.fixture
def grasping_tianji_station(monkeypatch):
    from unittest.mock import Mock

    from rlinf.envs.real.tianji import tcp

    monkeypatch.setattr(
        tcp, "get_hardware_config", lambda *a, **kw: tcp.TianjiConfig(node_rank=0)
    )
    station = Mock()
    image = np.zeros(tcp._IMAGE_SHAPE, np.uint8)
    station.observation_features = {
        name: {"shape": image.shape} for name in tcp._WRISTS
    }
    state = np.zeros(14, np.float32)
    state[13] = 0.009  # A closed right jaw can still measure 9 mm around an object.
    station.get_observation.return_value = {
        "state": state,
        "joint_state": np.zeros(14, np.float32),
        "gripper_targets": np.zeros(2, np.float32),
        **dict.fromkeys(tcp._WRISTS, image),
    }
    station.send_action.side_effect = lambda command: {"arms": command["arms"].copy()}
    owner = Mock()
    owner.child.return_value = station
    monkeypatch.setattr(tcp.TianjiRobot, "build", lambda _: owner)
    return station


@pytest.mark.parametrize(
    ("predicted", "applied"),
    [
        ((0.153, -0.003), (0.150, 0.0)),
        ((-0.005, 0.155), (0.0, 0.150)),
        ((0.052, 0.012), (0.052, 0.012)),
    ],
)
def test_tianji_grasp_projects_only_apertures(
    grasping_tianji_station, predicted, applied
):
    from rlinf.envs.real.tianji.tcp import TianjiTCPEnv

    env = TianjiTCPEnv({"is_dummy": False, "allow_gripper_overshoot": True})
    try:
        target = np.linspace(-0.4, 0.4, 14, dtype=np.float32)
        target[[6, 13]] = predicted
        original = target.copy()
        expected = target.copy()
        expected[[6, 13]] = applied
        obs, _, _, _, info = env.step(target)
        grasping_tianji_station.send_action.assert_called_once()
        sent = grasping_tianji_station.send_action.call_args.args[0]["arms"]
        np.testing.assert_array_equal(sent, expected)
        np.testing.assert_array_equal(info["accepted_action"], expected)
        np.testing.assert_array_equal(target, original)
        assert obs["state"]["tcp_gripper_pose"][13] == pytest.approx(0.009)
    finally:
        env.close()


@pytest.mark.parametrize(
    ("overrides", "shape", "field", "value"),
    [
        ({}, (14,), 13, -0.001),
        ({}, (14,), 6, 0.151),
        ({"allow_gripper_overshoot": True}, (14,), 13, -0.0051),
        ({"allow_gripper_overshoot": True}, (14,), 6, 0.1551),
        ({"allow_gripper_overshoot": True}, (14,), 0, np.nan),
        ({"allow_gripper_overshoot": True}, (14,), 13, np.inf),
        ({"allow_gripper_overshoot": True}, (1, 14), 13, 0.1),
    ],
    ids=[
        "strict-close",
        "strict-open",
        "overclose",
        "overopen",
        "nan-tcp",
        "inf-jaw",
        "wrong-shape",
    ],
)
def test_tianji_invalid_grasp_is_not_sent(
    grasping_tianji_station, overrides, shape, field, value
):
    from rlinf.envs.real.tianji.tcp import TianjiTCPEnv

    env = TianjiTCPEnv({"is_dummy": False, **overrides})
    try:
        target = np.zeros(shape, np.float32)
        target.flat[field] = value
        with pytest.raises(ValueError):
            env.step(target)
        grasping_tianji_station.send_action.assert_not_called()
    finally:
        env.close()


@pytest.mark.parametrize(
    "failure", [None, "front_tcp", "view_tcp", "cancel", "old_image"]
)
def test_wrist_view_gates_policy_start_and_each_episode(station, monkeypatch, failure):
    import time
    from types import SimpleNamespace

    from scipy.spatial.transform import Rotation

    from rlinf.robotics.parts.tianji.front_home import FRONT

    make, calls, state = station
    goal = FRONT.copy()
    goal[11] += np.deg2rad(5)
    view_path = np.stack((FRONT, goal))
    events = []
    state["measured"] = FRONT.copy()

    def fk(side, q):
        m = np.eye(4)
        m[:3, :3] = Rotation.from_euler("y", q[4] - FRONT[7 * side + 4]).as_matrix()
        return m

    home = SimpleNamespace(
        plan=lambda *_: np.stack((FRONT, FRONT)),
        plan_policy_view=lambda *args: view_path,
    )
    monkeypatch.setattr(device, "FrontHome", lambda _: home)
    monkeypatch.setattr(
        device.NativeArm, "kinematics", SimpleNamespace(fk_world=fk), raising=False
    )
    original_read = device.NativeArm.read
    original_fingers = device.NativeFingers.read

    def read(self):
        packet = original_read(self)
        q = state["measured"]
        poses = np.stack(
            [
                device.transform_to_pose6(fk(i, side))
                for i, side in enumerate(q.reshape(2, 7))
            ]
        )
        if (failure == "front_tcp" and not state.get("view")) or (
            failure == "view_tcp" and state.get("view")
        ):
            poses[1, 2] += 0.05
        return {**packet, "pose": poses.ravel(), "q": q.copy()}

    def read_fingers(self):
        packet = original_fingers(self)
        packet["image_times"] = np.full(
            2, 0.0 if failure == "old_image" else time.time()
        )
        # Distinguish post-view camera frames from the collection-pose frame.
        for im in packet["images"].values():
            im.fill(42 if state.get("view") else 0)
        return packet

    def move(self, geometry, path, stop, *, policy_view=False):
        if policy_view:
            np.testing.assert_array_equal(path[0], FRONT)
            np.testing.assert_array_equal(path[-1], goal)
            np.testing.assert_array_equal(state["measured"], FRONT)
            if failure == "cancel":
                raise InterruptedError("mock policy view cancelled")
        state["measured"] = path[-1].copy()
        state["view"] = policy_view
        events.append(("view" if policy_view else "front", time.monotonic()))

    def return_front(self, geometry, stop):
        move(self, geometry, np.stack((goal, FRONT)), stop)
        return True

    monkeypatch.setattr(device.NativeArm, "read", read)
    monkeypatch.setattr(device.NativeArm, "move_to_front", move, raising=False)
    monkeypatch.setattr(
        device.NativeArm, "return_to_front", return_front, raising=False
    )
    monkeypatch.setattr(device.NativeFingers, "read", read_fingers)
    robot = make(
        startup_front_model="model.xml",
        collection_start_tcp=np.zeros((2, 6)).tolist(),
        post_front_reset_delay_s=3.0,
        front_gripper_aperture_m=0.1,
        policy_view_right_joints_deg=np.rad2deg(goal[7:]).tolist(),
    )
    if failure is not None:
        with pytest.raises((RuntimeError, InterruptedError)):
            robot.connect()
        if failure == "front_tcp":
            assert not any(stage == "view" for stage, _ in events)
        assert robot._device is None
        return
    robot.connect()
    try:
        for repeat in [False, True]:
            if repeat:
                robot.return_to_front()
            assert time.monotonic() - events[-1][1] >= 3.0
            obs = robot.get_collection_start_observation()
            np.testing.assert_array_equal(obs["joint_state"], goal.astype(np.float32))
            assert obs["state"][11] == pytest.approx(np.deg2rad(5))
            assert (obs["right_wrist_view"] == 42).all()
        assert [name for name, _ in events] == ["front", "view"] * 2
        assert (
            calls.count("grips") == 1
        )  # Original aperture at front on episode return.
    finally:
        robot.disconnect()


@pytest.mark.parametrize(
    "failure",
    [None, "large_joint", "nonfinite", "position", "rotation", "collision", "cancel"],
)
def test_policy_wrist_plan_checks_every_setpoint_and_preserves_left(
    monkeypatch, failure
):
    from types import SimpleNamespace

    from scipy.spatial.transform import Rotation

    from rlinf.robotics.parts.tianji.front_home import FRONT, FrontHome

    actual = []
    planner = object.__new__(FrontHome)
    stop = threading.Event()
    if failure == "cancel":
        stop.set()
    right = np.rad2deg(FRONT[7:]).copy()
    right[4] += 5
    start = FRONT[11]
    halfway = start + np.deg2rad(2.5)

    def station_check(q):
        if failure == "collision" and abs(q[11] - halfway) < np.deg2rad(0.2):
            raise RuntimeError("intermediate obstacle")
        actual.append(q.copy())

    def fk(side, q):
        assert side == 1
        m = np.eye(4)
        angle = q[4] - start
        if abs(q[4] - halfway) < np.deg2rad(0.2):
            if failure == "position":
                m[0, 3] = 0.006
            if failure == "rotation":
                angle += np.deg2rad(12)
        m[:3, :3] = Rotation.from_euler("y", angle).as_matrix()
        return m

    monkeypatch.setattr(planner, "check", station_check)
    if failure == "large_joint":
        right[4] += 6
    elif failure == "nonfinite":
        right[4] = np.nan
    if failure:
        with pytest.raises((ValueError, RuntimeError, InterruptedError)):
            planner.plan_policy_view(
                SimpleNamespace(fk_world=fk), right.tolist(), 0.02, stop
            )
        return
    path = planner.plan_policy_view(
        SimpleNamespace(fk_world=fk), right.tolist(), 0.02, stop
    )
    np.testing.assert_allclose(actual, path)
    np.testing.assert_array_equal(path[:, :7], np.tile(FRONT[:7], (len(path), 1)))
    np.testing.assert_array_equal(path[0], FRONT)
    np.testing.assert_allclose(path[-1, 7:], np.deg2rad(right))
    assert np.max(np.abs(np.diff(np.rad2deg(path), axis=0))) <= 2 * 0.02
