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

"""Decode the two CCS-680 low-speed flags at the SDK feedback boundary."""

from types import SimpleNamespace

import numpy as np

import pytest
from rlinf.robotics.parts.tianji._control import MarvinArmConfig, MarvinArmSdk


def read_low_speed(left, right):
    feedback = {
        "states": [{"cur_state": 0, "err_code": 0} for _ in range(2)],
        "outputs": [
            {
                "fb_joint_pos": [0.0] * 7,
                "fb_joint_vel": [0.0] * 7,
                "frame_serial": 1,
                "low_speed_flag": flag,
            }
            for flag in (left, right)
        ],
    }
    config = MarvinArmConfig(
        sdk_root=".",
        robot_ip="127.0.0.1",
        enable_hardware=False,
        confirmed_estop=False,
        confirmed_joint_mapping=False,
        confirmed_robot_model="",
    )
    robot = SimpleNamespace(connect=lambda ip: True, subscribe=lambda buffer: feedback)
    sdk = MarvinArmSdk(config, robot=robot, dcss=object())
    sdk.connect()
    return sdk.read_state().low_speed


@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        (b"\x00", b"\x01", (False, True)),
        (b"\x01", b"\x00", (True, False)),
        (False, True, (False, True)),
        (1, 0, (True, False)),
        (np.uint8(0), np.bool_(True), (False, True)),
    ],
)
def test_low_speed_feedback(left, right, expected):
    assert read_low_speed(left, right) == expected


@pytest.mark.parametrize("value", [b"", b"\x00\x01", b"\x02", 2, "0", None])
def test_invalid_low_speed_feedback(value):
    with pytest.raises(ValueError, match="low_speed_flag"):
        read_low_speed(1, value)


@pytest.mark.parametrize(
    "case",
    [
        "ready",
        "delayed_echo",
        "transient_low_speed",
        "same_frame_for_gap",
        "periodic_motion",
        "velocity_alone",
        "drift",
        "frame_wrap",
        "frame_regression",
        "lost_physical",
        "passive",
        "stale_right",
        "frozen_after_first_update",
        "not_idle",
        "moving",
        "servo_fault",
        "joint_k",
        "joint_d",
        "joint_vel_ratio",
        "joint_acc_ratio",
        "tool_kine",
        "tool_dyn",
    ],
)
def test_idle_configuration_readback_before_torque(monkeypatch, case):
    from rlinf.robotics.parts.tianji import _control

    config = MarvinArmConfig(
        sdk_root=".",
        robot_ip="127.0.0.1",
        enable_hardware=False,
        confirmed_estop=False,
        confirmed_joint_mapping=False,
        confirmed_robot_model="",
        right_k=(12, 12, 12, 10, 4, 4, 4),
        tools_mm_deg=((0, -10, 0, 90, -90, 0), (0, 10, 0, -90, -90, 0)),
        tool_dynamics=((0.781,) + (0,) * 9, (0.759,) + (0,) * 9),
        joint_velocity_ratio=10,
        joint_acceleration_ratio=15,
    )
    elapsed = 0.0
    sample = 0
    timeout = 1.5

    def sleep(dt):
        nonlocal elapsed
        assert dt > 0
        elapsed += dt

    def subscribe(buffer):
        nonlocal sample
        sample += 1
        states = [{"cur_state": 0, "cmd_state": 0, "err_code": 0} for _ in range(2)]
        outputs = [
            {
                "frame_serial": sample,
                "fb_joint_pos": [10.0] * 7,
                "fb_joint_vel": [0.0] * 7,
                "fb_joint_posE": [10.0] * 7,
                "fb_joint_them": [23.0] * 7,
                "low_speed_flag": 1,
            }
            for _ in range(2)
        ]
        inputs = [
            {
                "joint_k": list(gains),
                "joint_d": list(damping),
                "joint_vel_ratio": config.joint_velocity_ratio,
                "joint_acc_ratio": config.joint_acceleration_ratio,
                "tool_kine": list(config.tools_mm_deg[i]),
                "tool_dyn": list(config.tool_dynamics[i]),
                "joint_cmd_pos": [10.0] * 7,
                "imp_type": 1,
                "in_frame_serial": sample,
            }
            for i, (gains, damping) in enumerate(
                [(config.left_k, config.left_d), (config.right_k, config.right_d)]
            )
        ]
        if case == "delayed_echo" and elapsed < 0.75:
            inputs[1]["joint_k"][0] += 1
        elif case == "transient_low_speed" and 0.65 <= elapsed < 0.8:
            outputs[1]["low_speed_flag"] = 0
        elif case == "same_frame_for_gap" and 0.60 <= elapsed < 1.39:
            outputs[1]["frame_serial"] = 60
        elif case == "periodic_motion" and sample % 15 == 0:
            outputs[1]["low_speed_flag"] = 0
        elif case == "velocity_alone":
            outputs[1]["fb_joint_vel"][6] = -1.2
        elif case == "drift":
            outputs[1]["fb_joint_pos"][6] += sample * 0.02
        elif case == "frame_wrap":
            for side in outputs:
                side["frame_serial"] = (
                    sample + _control.FRAME_MODULUS - 60
                ) % _control.FRAME_MODULUS
        elif case == "frame_regression" and sample == 3:
            outputs[1]["frame_serial"] = 1
        elif case == "lost_physical" and sample == 2:
            for key in ("fb_joint_pos", "fb_joint_posE", "fb_joint_them"):
                outputs[1][key] = [0.0] * 7
        elif case == "passive":
            return {"states": states, "outputs": outputs}
        elif case == "stale_right":
            outputs[1]["frame_serial"] = 1
        elif case == "frozen_after_first_update":
            outputs[1]["frame_serial"] = min(sample, 2)
        elif case == "not_idle":
            states[1]["cur_state"] = 103
        elif case == "moving":
            outputs[1]["low_speed_flag"] = 0
        elif case == "servo_fault" and sample >= 2:
            states[1].update(cur_state=100, err_code=2)
        elif case in ("joint_vel_ratio", "joint_acc_ratio"):
            inputs[1][case] += 1
        elif case in ("joint_k", "joint_d", "tool_kine", "tool_dyn"):
            inputs[1][case][0] += 1
        return {"states": states, "outputs": outputs, "inputs": inputs}

    clock = SimpleNamespace(monotonic=lambda: elapsed, sleep=sleep)
    monkeypatch.setattr(_control, "time", clock)
    robot = SimpleNamespace(connect=lambda ip: True, subscribe=subscribe)
    sdk = MarvinArmSdk(config, robot=robot, dcss=object())
    sdk.connect()
    if case == "passive":
        feedback = sdk.wait_for_stationary_idle(timeout)
        assert 0.25 <= elapsed < 0.5
        assert feedback.frame_serial == (sample, sample)
    elif case in ("ready", "delayed_echo", "transient_low_speed", "frame_wrap"):
        feedback = sdk.wait_for_idle_configuration(timeout)
        quiet_start = {"delayed_echo": 0.75, "transient_low_speed": 0.8}.get(case, 0.5)
        assert elapsed >= quiet_start + 0.25
        expected_frame = (
            (sample - 60) % _control.FRAME_MODULUS if case == "frame_wrap" else sample
        )
        assert feedback.frame_serial == (expected_frame, expected_frame)
    else:
        with pytest.raises((RuntimeError, TimeoutError)) as caught:
            sdk.wait_for_idle_configuration(timeout)
        if case in ("servo_fault", "lost_physical"):
            assert sample == 2
        elif case == "frame_regression":
            assert sample == 3 and "regressed" in str(caught.value)
        elif case == "velocity_alone":
            assert "1.20 deg/s (right J7)" in str(caught.value)


@pytest.fixture
def native_startup(monkeypatch, tmp_path):
    from threading import Lock
    from unittest.mock import Mock

    from rlinf.robotics.parts.tianji import arm, device
    from rlinf.robotics.parts.tianji._types import ArmFeedback

    monkeypatch.setattr(arm, "MarvinKinematics", lambda _: None)
    profile = dict(
        device.load_profile(None),
        enable_hardware=True,
        confirmed_estop=True,
        confirmed_joint_mapping=True,
        confirmed_robot_model="CCS-680",
    )
    native = arm.NativeArm(str(tmp_path), profile)
    sdk = Mock(spec=MarvinArmSdk)
    feedback = ArmFeedback(
        np.zeros(14), np.zeros(14), (5, 7), (0, 0), (0, 0), (True, True)
    )
    latest = ArmFeedback(
        np.linspace(-0.001, 0.001, 14),
        np.zeros(14),
        (10, 12),
        (0, 0),
        (0, 0),
        (True, True),
    )
    lock = Lock()
    assert lock.acquire(blocking=False)
    monkeypatch.setattr(arm, "_SESSION", lock)
    native._sdk = sdk
    sdk.wait_for_stationary_idle.return_value = feedback
    monkeypatch.setattr(native, "_sample", lambda: (latest, (True, True)))
    sdk.wait_for_idle_configuration.return_value = latest
    yield native, sdk, latest, lock
    native.close()


def test_enable_holds_latest_verified_idle_joints(native_startup):
    native, sdk, latest, _ = native_startup
    native.enable()

    methods = [call[0] for call in sdk.mock_calls]
    assert methods.index("wait_for_stationary_idle") < methods.index("configure")
    assert methods.index("configure") < methods.index("wait_for_idle_configuration")
    assert (
        methods.index("wait_for_idle_configuration")
        < methods.index("enter_joint_impedance")
        < methods.index("hold")
    )
    sdk.hold.assert_called_once()
    np.testing.assert_array_equal(sdk.hold.call_args.args[0], latest.q_rad)


def test_enable_refuses_wrist_sag_after_path_check(native_startup):
    native, sdk, latest, _ = native_startup
    start = latest.q_rad.copy()
    start[-1] -= np.deg2rad(36)
    with pytest.raises(RuntimeError, match="right J7 moved 36.00 deg"):
        native.enable(planned_start=start)
    sdk.enter_joint_impedance.assert_not_called()
    sdk.hold.assert_not_called()


def test_enable_cancelled_while_waiting_for_configuration(native_startup):
    from threading import Event

    native, sdk, latest, _ = native_startup
    stop = Event()

    def confirm_configuration(timeout):
        stop.set()
        return latest

    sdk.wait_for_idle_configuration.side_effect = confirm_configuration
    with pytest.raises(InterruptedError, match="before torque"):
        native.enable(planned_start=latest.q_rad, stop=stop)
    sdk.enter_joint_impedance.assert_not_called()
    sdk.hold.assert_not_called()


@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_partial_enable_disables_before_diagnostics(native_startup, cleanup_fails):
    from rlinf.robotics.parts.tianji._control import MarvinModeError

    native, sdk, _, lock = native_startup
    mode_fault = MarvinModeError("joint impedance switch failed", (0, 2))
    sdk.enter_joint_impedance.side_effect = mode_fault
    sdk.servo_fault_detail.return_value = "; right servo fault: joint 3"
    if cleanup_fails:
        sdk.set_idle_after_failed_enable.side_effect = TimeoutError("cleanup timed out")

    with pytest.raises(MarvinModeError) as exc:
        native.enable()

    assert exc.value is mode_fault
    assert mode_fault.error_code == (0, 2)
    sdk.hold.assert_not_called()
    sdk.set_idle.assert_not_called()
    sdk.set_idle_after_failed_enable.assert_called_once()
    sdk.disconnect.assert_called_once()
    methods = [call[0] for call in sdk.mock_calls]
    assert methods.index("set_idle_after_failed_enable") < methods.index("disconnect")
    if cleanup_fails:
        assert any("cleanup timed out" in note for note in mode_fault.__notes__)
    else:
        sdk.servo_fault_detail.assert_called_once_with((0, 2))
        assert (
            methods.index("set_idle_after_failed_enable")
            < methods.index("servo_fault_detail")
            < methods.index("disconnect")
        )
    assert not lock.locked()
