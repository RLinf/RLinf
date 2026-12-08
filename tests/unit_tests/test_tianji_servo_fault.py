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

"""Exercise mode-switch fault diagnostics without a vendor or hardware connection."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from rlinf.robotics.parts.tianji import _control
from rlinf.robotics.parts.tianji._control import (
    MarvinArmConfig,
    MarvinArmSdk,
    MarvinModeError,
)


def make_sdk(robot):
    config = MarvinArmConfig(
        sdk_root=".",
        robot_ip="127.0.0.1",
        enable_hardware=False,
        confirmed_estop=False,
        confirmed_joint_mapping=False,
        confirmed_robot_model="",
    )
    return MarvinArmSdk(config, robot=robot, dcss=object())


@pytest.mark.parametrize(
    ("readout", "expected_detail"),
    [
        ("joint 4: 0x1234", "right servo fault: joint 4: 0x1234"),
        ("None", "right servo fault: no joint code returned"),
        (OSError("timeout"), "right servo fault: joint codes unavailable"),
    ],
)
def test_mode_fault_reports_joint_detail_once(readout, expected_detail):
    raw = {
        "states": [
            {"cur_state": 103, "err_code": 0},
            {"cur_state": 100, "err_code": 2},
        ],
        "outputs": [
            {
                "fb_joint_pos": [0] * 7,
                "fb_joint_vel": [0] * 7,
                "frame_serial": 1,
                "low_speed_flag": 1,
            }
            for _ in range(2)
        ],
        "inputs": [{"imp_type": 1}, {"imp_type": 1}],
    }
    getter = Mock(return_value=readout)
    if isinstance(readout, Exception):
        getter.side_effect = readout
    robot = SimpleNamespace(subscribe=lambda dcss: raw, get_servo_error_code=getter)
    sdk = make_sdk(robot)

    with pytest.raises(MarvinModeError) as caught:
        sdk._wait_for_mode(3, 0.0, "joint impedance switch")
    assert "((103, 100), (0, 2), (1, 1))" in str(caught.value)
    assert caught.value.error_code == (0, 2)
    getter.assert_not_called()  # Faulted activation must dispatch idle first.
    assert expected_detail in sdk.servo_fault_detail(caught.value.error_code)
    getter.assert_called_once_with("B", lang="EN")

    with pytest.raises(RuntimeError, match="idle mode switch failed"):
        sdk._wait_for_mode(0, 0.0, "idle mode switch")
    getter.assert_called_once_with("B", lang="EN")


class Clock:
    def __init__(self):
        self.ticks = 0

    def monotonic(self):
        return self.ticks / 100.0

    def sleep(self, duration):
        self.ticks += round(duration * 100)


def partial_enable(monkeypatch, sample):
    batches = []
    pending = []

    def set_state(*, arm, state):
        assert state == 0
        pending.append(arm)
        return True

    def send_cmd():
        batches.append(pending.copy())
        pending.clear()
        return True

    clock = Clock()
    monkeypatch.setattr(_control, "time", clock)
    robot = SimpleNamespace(
        clear_set=lambda: True,
        set_state=set_state,
        send_cmd=send_cmd,
        connect=lambda ip: True,
    )
    sdk = make_sdk(robot)
    sdk.connect()

    def read_state():
        states, errors, frames = sample(clock.ticks, batches)
        return SimpleNamespace(arm_state=states, error_code=errors, frame_serial=frames)

    monkeypatch.setattr(sdk, "read_state", read_state)
    return sdk, batches


@pytest.mark.parametrize("faulted_side", [0, 1])
def test_partial_enable_retries_only_healthy_arm(monkeypatch, caplog, faulted_side):
    def sample(tick, batches):
        healthy = 103 if tick < 5 else 3
        if len(batches) == 2:
            healthy = 109 if tick < 14 else 0
        states = [healthy, healthy]
        states[faulted_side] = 100
        errors = [0, 0]
        errors[faulted_side] = 2
        return tuple(states), tuple(errors), (tick, tick)

    sdk, batches = partial_enable(monkeypatch, sample)
    sdk.set_idle_after_failed_enable()
    assert batches == [["A", "B"], [["B", "A"][faulted_side]]]
    assert "retained controller fault" in caplog.text


@pytest.mark.parametrize(
    "remaining", ["transitioning", "frozen", "active", "fault_without_code"]
)
def test_partial_enable_times_out_without_confirmed_shutdown(monkeypatch, remaining):
    def sample(tick, batches):
        healthy_state = {
            "transitioning": 103,
            "frozen": 0,
            "active": 3,
            "fault_without_code": 100,
        }[remaining]
        healthy_frame = 0 if remaining == "frozen" else tick
        return (healthy_state, 100), (0, 2), (healthy_frame, tick)

    sdk, batches = partial_enable(monkeypatch, sample)
    with pytest.raises(TimeoutError, match="could not verify idle"):
        sdk.set_idle_after_failed_enable()
    assert batches == ([["A", "B"], ["A"]] if remaining == "active" else [["A", "B"]])


def test_partial_enable_accepts_both_idle_with_fresh_frames(monkeypatch):
    sdk, batches = partial_enable(monkeypatch, lambda t, _: ((0, 0), (0, 0), (t, t)))
    sdk.set_idle_after_failed_enable()
    assert batches == [["A", "B"]]


def test_mode_fault_survives_worker_transport():
    import pickle

    error = MarvinModeError("joint impedance switch failed", (0, 2))
    error.add_note("right servo fault: J7")
    restored = pickle.loads(pickle.dumps(error))
    assert str(restored) == "joint impedance switch failed"
    assert restored.error_code == (0, 2)
    assert restored.__notes__ == ["right servo fault: J7"]
