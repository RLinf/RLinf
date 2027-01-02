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

"""Go2 high-level SDK2 adapter; no joint commands or posture transitions.

Velocity uses m/s, m/s, rad/s, as SportClient.Move does. A watchdog requests
StopMove when commands or state reception expire. It cannot stop a robot
through a broken network or after this process is killed.
"""

from __future__ import annotations

import copy
import threading
import time
from contextlib import ExitStack
from functools import cache
from typing import Any

import numpy as np

from rlinf.robotics.go2_dds import go2_dds_session
from rlinf.utils.logging import get_logger

from ..base import Action, FaultLevel, Features, HealthStatus, Observation
from .base import MobileBase

STATE_SHAPES = {
    "rpy": (3,),
    "gyroscope": (3,),
    "joint_position": (12,),
    "joint_velocity": (12,),
    "battery_voltage": (1,),
    "foot_force_raw": (4,),
}


@cache
def _sport_transport() -> Any:
    # SDK2's SportClient creates a reply-reader thread and offers no close method.
    from unitree_sdk2py.go2.sport.sport_client import SportClient

    client = SportClient()
    client.Init()
    return client


@MobileBase.register("unitree_go2")
class Go2Base(MobileBase):
    """One Go2 high-level controller per process, read-only by default.

    Args:
        interface: Explicit network interface connected to the robot.
        enable_motion: Permit nonzero Move calls after on-site authorization.
        command_timeout: Seconds without a new action before requesting stop.
        state_timeout: Maximum local state reception age in seconds.
        rpc_timeout: Timeout for acknowledged SDK calls, in seconds.

    Nonzero velocities are rejected outside the official example's axis
    magnitudes: 0.3 m/s forward/lateral and 0.5 rad/s yaw. These are adapter
    limits, not manufacturer safety ratings. Foot forces are unvalidated raw
    readings. State age measures reception, not sensor acquisition time.
    """

    SDK = "unitree_sdk2py"

    def __init__(
        self,
        interface: str,
        *,
        enable_motion: bool = False,
        command_timeout: float = 0.5,
        state_timeout: float = 0.5,
        rpc_timeout: float = 1.0,
    ) -> None:
        if not isinstance(enable_motion, bool):
            raise TypeError("enable_motion must be a boolean")
        if not interface.strip():
            raise ValueError("Go2 requires an explicit network interface.")
        for name, value in (
            ("command_timeout", command_timeout),
            ("state_timeout", state_timeout),
            ("rpc_timeout", rpc_timeout),
        ):
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive, got {value}.")
        self.interface = interface
        self.enable_motion = enable_motion
        self.command_timeout = command_timeout
        self.state_timeout = state_timeout
        self.rpc_timeout = rpc_timeout
        self._go2_lock = threading.RLock()
        self._send_lock = threading.Lock()
        self._dds = ExitStack()
        self._state_lock = threading.Lock()
        self._state: Observation | None = None
        self._received_at = 0.0
        self._state_gap = False
        self._ready = threading.Event()
        self._watchdog_shutdown = threading.Event()
        self._watchdog_thread: threading.Thread | None = None
        self._subscriber: Any = None
        self._client: Any = None
        self._move_client: Any = None
        self._move_in_flight = False
        self._deadline: float | None = None
        self._retry_stop_at: float | None = None
        self._fault: str | None = None
        self._stop_fault: str | None = None
        self._go2_logger = get_logger()

    @property
    def observation_features(self) -> Features:
        """Return raw SDK state shapes; feet are not contact labels."""
        return {
            name: {"shape": shape, "dtype": "float32"}
            for name, shape in STATE_SHAPES.items()
        }

    @property
    def action_features(self) -> Features:
        """Return body velocity shape, in m/s, m/s, rad/s."""
        return {"velocity": {"shape": (3,), "dtype": "float32"}}

    def _on_state(self, state: Any) -> None:
        try:
            reading = {
                "rpy": state.imu_state.rpy,
                "gyroscope": state.imu_state.gyroscope,
                "joint_position": [m.q for m in state.motor_state[:12]],
                "joint_velocity": [m.dq for m in state.motor_state[:12]],
                "battery_voltage": [state.power_v],
                "foot_force_raw": state.foot_force,
            }
            values = {
                k: np.asarray(v, dtype=np.float32).copy() for k, v in reading.items()
            }
            if any(
                values[k].shape != shape or not np.isfinite(values[k]).all()
                for k, shape in STATE_SHAPES.items()
            ):
                return
        except (AttributeError, TypeError, ValueError):
            return
        with self._state_lock:
            now = time.monotonic()
            if now - self._received_at > self.state_timeout:
                self._state_gap = True
            self._state = values
            self._received_at = now
        self._ready.set()

    def _open(self) -> Any:
        from unitree_sdk2py.core.channel import ChannelSubscriber
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_

        self._dds.enter_context(go2_dds_session(self.interface))
        try:
            self._ready.clear()
            self._watchdog_shutdown.clear()
            self._fault = None
            self._stop_fault = None
            self._retry_stop_at = None
            self._deadline = None
            self._subscriber = ChannelSubscriber("rt/lowstate", LowState_)
            self._subscriber.Init(self._on_state, 1)
            if not self._ready.wait(self.state_timeout):
                raise TimeoutError(
                    "No valid Go2 lowstate received; motion stays disabled."
                )
            if self.enable_motion is True:
                self._client = _sport_transport()
                self._client.SetTimeout(self.rpc_timeout)
                self._stop()
                # One writer preserves DDS command order across the two timeout settings.
                self._move_client = copy.copy(self._client)
                self._watchdog_thread = threading.Thread(
                    target=self._watchdog, name="go2-command-watchdog", daemon=True
                )
                self._watchdog_thread.start()
            return self._subscriber
        except BaseException:
            self._cleanup()
            raise

    def _motion_expired(self, now: float) -> bool:
        if self._deadline is None:
            return False
        with self._state_lock:
            return (
                self._state_gap
                or now >= self._deadline
                or now - self._received_at > self.state_timeout
            )

    def _active_fault(self) -> str | None:
        return self._stop_fault or self._fault

    def _stop(self) -> None:
        if self._fault is None and self._motion_expired(time.monotonic()):
            self._fault = "Command or state timed out; reconnect before motion."
        if self._client is None:
            self._deadline = None
            return
        try:
            code = self._client.StopMove()
            if code != 0:
                raise RuntimeError(f"StopMove returned {code}")
        except KeyboardInterrupt as exc:
            detail = str(exc) or type(exc).__name__
            self._stop_fault = (
                f"StopMove unconfirmed ({detail}); use the remote emergency stop."
            )
            if self._fault is None:
                self._fault = self._stop_fault
            self._retry_stop_at = time.monotonic() + 0.2
            raise
        except Exception as exc:
            self._stop_fault = (
                f"StopMove unconfirmed ({exc}); use the remote emergency stop."
            )
            if self._fault is None:
                self._fault = self._stop_fault
            self._retry_stop_at = time.monotonic() + 0.2
            raise RuntimeError(self._stop_fault) from exc
        self._stop_fault = None
        self._deadline = None
        # A pending Move can publish after a successful StopMove.
        self._retry_stop_at = time.monotonic() + 0.2 if self._move_in_flight else None

    def _trip(self, reason: str, *, retry_now: bool = False) -> None:
        if self._retry_stop_at is not None and not retry_now:
            return
        if self._fault is None:
            self._fault = reason
        self._stop()

    def _watchdog(self) -> None:
        while not self._watchdog_shutdown.wait(0.02):
            with self._go2_lock:
                now = time.monotonic()
                try:
                    if self._retry_stop_at is not None:
                        if now >= self._retry_stop_at:
                            self._stop()
                        continue
                    if self._motion_expired(now):
                        self._trip(
                            "Command or state timed out; reconnect before motion."
                        )
                except Exception:
                    self._go2_logger.exception(
                        "Go2 stop unconfirmed; use remote emergency stop"
                    )

    def diagnose(self) -> HealthStatus:
        """Report a latched motion fault until the operator reconnects."""
        with self._go2_lock:
            fault = self._active_fault()
            if fault is not None:
                return HealthStatus(
                    healthy=False,
                    level=FaultLevel.UNRECOVERABLE_FAULT,
                    error_message=fault,
                )
            return super().diagnose()

    def clear_errors(self) -> bool:
        """A motion fault can only be cleared by reconnecting."""
        with self._go2_lock:
            return self._active_fault() is None

    def reset(self) -> None:
        """Request StopMove after pending sends; faults remain latched until reconnect."""
        with self._send_lock, self._go2_lock:
            self._stop()

    def get_observation(self) -> Observation:
        """Read a copied recent state; stale reception trips the motion latch."""
        if not self.is_connected:
            raise RuntimeError("Connect Go2 before reading observations.")
        with self._go2_lock:
            with self._state_lock:
                expired = time.monotonic() - self._received_at > self.state_timeout or (
                    self._deadline is not None and self._state_gap
                )
                reading = (
                    None
                    if self._state is None
                    else {k: v.copy() for k, v in self._state.items()}
                )
            if reading is None or expired:
                reason = "Go2 state reception expired; reconnect before motion."
                if self.enable_motion is True:
                    self._trip(reason)
                raise TimeoutError(self._stop_fault or reason)
            return reading

    def send_action(self, action: Action) -> Observation:
        """Send a bounded velocity; returned values are commands, not feedback."""
        move_client = self._move_client
        command_deadline = time.monotonic() + self.command_timeout
        if not self.is_connected:
            raise RuntimeError("Connect Go2 before sending actions.")
        with self._send_lock:
            if self._watchdog_shutdown.is_set() or self._move_client is not move_client:
                raise RuntimeError(
                    "Go2 connection is closing; no actions are permitted."
                )
            try:
                if set(action) != {"velocity"}:
                    raise ValueError("Go2 action must contain only 'velocity'.")
                velocity = np.array(action["velocity"], dtype=np.float32, copy=True)
                limit = np.asarray([0.3, 0.3, 0.5], dtype=np.float32)
                if (
                    velocity.shape != (3,)
                    or not np.isfinite(velocity).all()
                    or (np.abs(velocity) > limit).any()
                ):
                    raise ValueError(
                        "Expected finite velocity (3,) within [0.3, 0.3, 0.5]."
                    )
                with self._go2_lock:
                    if not np.any(velocity):
                        self._stop()
                        return {"velocity": velocity}
                    if self.enable_motion is not True:
                        raise PermissionError(
                            "Go2 is read-only; enable_motion is false."
                        )
                    fault = self._active_fault()
                    if fault is not None:
                        raise RuntimeError(fault)
                    now = time.monotonic()
                    if self._deadline is not None and now >= self._deadline:
                        raise TimeoutError(
                            "Go2 command expired; reconnect before motion."
                        )
                    with self._state_lock:
                        if self._deadline is None:
                            self._state_gap = False
                        elif self._state_gap:
                            raise TimeoutError(
                                "Go2 state reception expired before dispatch; reconnect before motion."
                            )
                        state_deadline = self._received_at + self.state_timeout
                    expires = min(
                        command_deadline, state_deadline, now + self.rpc_timeout
                    )
                    if self._deadline is not None:
                        expires = min(expires, self._deadline)
                    # Expire an unmatched Move at the first 100-ms SDK2 discovery poll.
                    if now >= expires:
                        raise TimeoutError(
                            "Go2 Move expired before dispatch; reconnect before motion."
                        )
                    move_client.SetTimeout(min(expires - now, self.rpc_timeout, 0.1))
                    self._deadline = expires
                    self._move_in_flight = True
                if time.monotonic() >= expires:
                    raise TimeoutError(
                        "Go2 Move expired before dispatch; reconnect before motion."
                    )
                code = move_client.Move(*(float(v) for v in velocity))
                with self._go2_lock:
                    if (
                        self._active_fault() is not None
                        or self._deadline is None
                        or time.monotonic() >= expires
                    ):
                        raise TimeoutError(
                            "Go2 Move expired or stopped during dispatch; reconnect before motion."
                        )
                    if code != 0:
                        raise RuntimeError(f"Move send returned {code}.")
                    self._move_in_flight = False
                    self._deadline = command_deadline
                return {"velocity": velocity}
            except BaseException as exc:
                # A prior watchdog stop may have preceded a stalled SDK write.
                with self._go2_lock:
                    had_pending_move = self._move_in_flight
                    self._move_in_flight = False
                    if self.enable_motion is True:
                        reason = (
                            str(exc)
                            if isinstance(exc, TimeoutError) and str(exc)
                            else "Go2 action failed; reconnect before motion."
                        )
                        self._trip(
                            reason,
                            retry_now=had_pending_move,
                        )
                raise

    def _cleanup(self) -> None:
        # Let the watchdog cover an in-flight write until its final stop has run.
        with self._send_lock, self._go2_lock:
            self._watchdog_shutdown.set()
        try:
            try:
                if (
                    self._watchdog_thread is not None
                    and self._watchdog_thread.is_alive()
                ):
                    self._watchdog_thread.join()
            finally:
                self._watchdog_thread = None
                with self._go2_lock:
                    self._stop()
        finally:
            try:
                if self._subscriber is not None:
                    self._subscriber.Close()
            finally:
                self._subscriber = None
                self._client = None
                self._move_client = None
                self._dds.close()

    def _release(self, device: Any) -> None:
        """Stop before closing the state subscriber; propagate stop failures."""
        self._cleanup()
