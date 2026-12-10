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

"""Verify Go2 posture requests with MuJoCo dynamics and a simulated PD controller.

Run with PYTHONPATH=.:tests so the in-memory SDK transport can be imported.
The simulator owns gravity, contacts and joint integration. The SDK edge maps
posture requests to joint targets; it does not reproduce Unitree's controller.
"""

import argparse
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from rlinf.utils.logging import get_logger

logger = get_logger()


class PhysicsGo2:
    """Integrate a free-base Go2 using bounded joint torques."""

    def __init__(self, scene: Path) -> None:
        import mujoco

        self.mj = mujoco
        self.model = mujoco.MjModel.from_xml_path(str(scene))
        if (self.model.nq, self.model.nv, self.model.nu) != (19, 18, 12):
            raise ValueError(
                "Expected the Menagerie Go2 model with a free base and 12 motors"
            )
        self.model.opt.timestep = 0.002
        self.data = mujoco.MjData(self.model)
        self.base_id = self.model.body("base").id
        self.down = np.tile([0.0, 1.35, -2.7], 4)
        self.up = np.tile([0.0, 0.9, -1.8], 4)
        self.start = self.down.copy()
        self.target = self.down.copy()
        self.changed_at = 0.0
        # Set the initial condition once. Subsequent motion uses mj_step only.
        self.data.qpos[:7] = [0, 0, 0.12, 1, 0, 0, 0]
        self.data.qpos[7:] = self.down
        mujoco.mj_forward(self.model, self.data)
        self.foot_ids = [self.model.geom(name).id for name in ("FR", "FL", "RR", "RL")]
        self.sdk_order = np.array([3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8])

    def request(self, posture: str) -> None:
        """Begin a two-second smooth joint-reference transition."""
        self.start = self.data.qpos[7:].copy()
        self.target = self.down.copy() if posture == "stand_down" else self.up.copy()
        self.changed_at = self.data.time

    def step(self, lateral_force: float = 0.0) -> None:
        """Advance physics with gravity compensation and torque-limited PD."""
        blend = min((self.data.time - self.changed_at) / 2.0, 1.0)
        blend = blend * blend * (3.0 - 2.0 * blend)
        desired = self.start * (1.0 - blend) + self.target * blend
        torque = (
            80.0 * (desired - self.data.qpos[7:])
            - 3.0 * self.data.qvel[6:]
            + self.data.qfrc_bias[6:]
        )
        self.data.ctrl[:] = np.clip(
            torque,
            self.model.actuator_ctrlrange[:, 0],
            self.model.actuator_ctrlrange[:, 1],
        )
        self.data.xfrc_applied[self.base_id, 1] = lateral_force
        previous_time = float(self.data.time)
        self.mj.mj_step(self.model, self.data)
        numerical_warnings = [
            warning.name
            for warning in (
                self.mj.mjtWarning.mjWARN_BADQPOS,
                self.mj.mjtWarning.mjWARN_BADQVEL,
                self.mj.mjtWarning.mjWARN_BADQACC,
                self.mj.mjtWarning.mjWARN_BADCTRL,
            )
            if self.data.warning[warning].number
        ]
        if numerical_warnings:
            raise RuntimeError(f"MuJoCo numerical instability: {numerical_warnings}")
        expected_time = previous_time + self.model.opt.timestep
        if not math.isclose(self.data.time, expected_time, rel_tol=0, abs_tol=1e-9):
            raise RuntimeError(
                f"MuJoCo time discontinuity: expected {expected_time}, got {self.data.time}"
            )
        if (
            not np.isfinite(self.data.qpos).all()
            or not np.isfinite(self.data.qvel).all()
        ):
            raise RuntimeError("Nonfinite Go2 physics state")

    def foot_forces(self) -> np.ndarray:
        """Sum normal contact forces on the four feet in SDK order."""
        forces = np.zeros(4)
        contact_force = np.zeros(6)
        for index, contact in enumerate(self.data.contact):
            self.mj.mj_contactForce(self.model, self.data, index, contact_force)
            for foot, geom_id in enumerate(self.foot_ids):
                if geom_id in (contact.geom1, contact.geom2):
                    forces[foot] += abs(contact_force[0])
        return forces

    def state(self) -> SimpleNamespace:
        """Expose physics readings to the production RLinf Go2 adapter."""
        rotation = self.data.xmat[self.base_id].reshape(3, 3)
        rpy = [
            math.atan2(rotation[2, 1], rotation[2, 2]),
            math.asin(float(np.clip(-rotation[2, 0], -1, 1))),
            math.atan2(rotation[1, 0], rotation[0, 0]),
        ]
        joints = self.data.qpos[7:][self.sdk_order]
        rates = self.data.qvel[6:][self.sdk_order]
        return SimpleNamespace(
            imu_state=SimpleNamespace(rpy=rpy, gyroscope=self.data.qvel[3:6].copy()),
            motor_state=[SimpleNamespace(q=q, dq=dq) for q, dq in zip(joints, rates)],
            power_v=31.5,  # Fixed fixture value; battery dynamics are not modeled.
            foot_force=self.foot_forces(),
        )

    def metrics(self) -> dict:
        """Measure height, tilt, speed and supporting feet from physics."""
        return {
            "height_m": float(self.data.qpos[2]),
            "tilt_rad": math.acos(
                float(np.clip(self.data.xmat[self.base_id, 8], -1, 1))
            ),
            "linear_speed_m_s": float(np.linalg.norm(self.data.qvel[:3])),
            "supporting_feet": int(np.count_nonzero(self.foot_forces() > 1.0)),
        }


def run(scene: Path, output: Path) -> dict:
    """Exercise the real posture adapter against a simulated SDK transport."""
    import cv2
    import imageio_ffmpeg
    import mujoco
    from robot_mocks.unitree_go2 import FakeGo2SDK

    from rlinf.robotics.parts.mobility.unitree_go2 import Go2Base, _sport_transport

    output.mkdir(parents=True, exist_ok=False)
    plant = PhysicsGo2(scene)
    sdk = FakeGo2SDK()
    modules = sdk.modules()
    client = modules["unitree_sdk2py.go2.sport.sport_client"].SportClient

    def request(posture):
        def invoke(self):
            sdk.events.append((posture,))
            plant.request(posture)
            return 0

        return invoke

    client.StandUp = request("stand_up")
    client.StandDown = request("stand_down")
    client.BalanceStand = request("balance_stand")
    sdk.publish = lambda: sdk.callback(plant.state())
    video = output / "go2-postures.mp4"
    renderer = mujoco.Renderer(plant.model, height=360, width=640)
    encoder = imageio_ffmpeg.write_frames(
        str(video), (640, 360), fps=30, macro_block_size=2
    )
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [0, 0, 0.18]
    camera.distance = 1.5
    camera.azimuth = 135
    camera.elevation = -18
    frames = 0
    rows = []
    results = []
    stages = [
        ("settle", 2.0),
        ("stand_up", 5.0),
        ("balance_stand", 4.0),
        ("stand_down", 5.0),
    ]
    _sport_transport.cache_clear()
    try:
        encoder.send(None)
        with patch.dict(sys.modules, modules):
            base = Go2Base("physics-only", enable_motion=True)
            try:
                base.connect()
                for posture, duration in stages:
                    initial = plant.metrics()
                    if posture != "settle":
                        base.set_posture(posture)
                    start = plant.data.time
                    stage_rows = []
                    for _ in range(round(duration / plant.model.opt.timestep)):
                        elapsed = plant.data.time - start
                        force = (
                            15.0
                            if posture == "balance_stand" and 1.5 <= elapsed < 1.65
                            else 0.0
                        )
                        plant.step(force)
                        sdk.publish()
                        if plant.data.time >= frames / 30:
                            metrics = plant.metrics()
                            row = {
                                "time": float(plant.data.time),
                                "posture": posture,
                                "force_y_n": force,
                                **metrics,
                            }
                            rows.append(row)
                            stage_rows.append(row)
                            renderer.update_scene(plant.data, camera=camera)
                            frame = renderer.render()
                            cv2.putText(
                                frame,
                                "MuJoCo | simulated PD controller",
                                (15, 25),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.55,
                                (255, 255, 255),
                                1,
                            )
                            cv2.putText(
                                frame,
                                f"{posture} | t={plant.data.time:.2f}s | height={metrics['height_m']:.3f}m",
                                (15, 50),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.5,
                                (255, 255, 255),
                                1,
                            )
                            encoder.send(frame)
                            if posture != "settle" and elapsed >= duration - 0.05:
                                cv2.imwrite(
                                    str(output / f"{posture}.png"),
                                    cv2.cvtColor(frame, cv2.COLOR_RGB2BGR),
                                )
                            frames += 1
                    final = plant.metrics()
                    if posture == "settle":
                        continue
                    stable = (
                        final["tilt_rad"] < 0.15 and final["linear_speed_m_s"] < 0.05
                    )
                    passed = stable
                    if posture == "stand_down":
                        passed = (
                            passed
                            and 0.07 < final["height_m"] < 0.16
                            and initial["height_m"] - final["height_m"] > 0.08
                        )
                    else:
                        passed = (
                            passed
                            and 0.22 < final["height_m"] < 0.36
                            and final["supporting_feet"] >= 3
                        )
                    if posture == "stand_up":
                        passed = (
                            passed and final["height_m"] - initial["height_m"] > 0.08
                        )
                    if posture == "balance_stand":
                        passed = (
                            passed and max(r["tilt_rad"] for r in stage_rows) < 0.25
                        )
                    results.append(
                        {
                            "posture": posture,
                            "passed": passed,
                            "initial": initial,
                            "final": final,
                        }
                    )
                    logger.info("%s: %s", posture, results[-1])
            finally:
                base.disconnect()
    finally:
        _sport_transport.cache_clear()
        try:
            renderer.close()
        finally:
            encoder.close()
    report = {
        "simulator": f"MuJoCo {mujoco.__version__}",
        "model": str(scene),
        "hardware_access": False,
        "controller": "PD kp=80 kd=3 with joint bias compensation and model torque limits",
        "integration_timestep_s": 0.002,
        "balance_push": {"force_y_n": 15, "duration_s": 0.15},
        "acceptance": {
            "final_tilt_max_rad": 0.15,
            "final_speed_max_m_s": 0.05,
            "standing_height_range_m": [0.22, 0.36],
            "standing_supporting_feet_min": 3,
            "lying_height_range_m": [0.07, 0.16],
            "height_change_min_m": 0.08,
            "balance_peak_tilt_max_rad": 0.25,
        },
        "sdk_transport": "in-memory SDK edge calling the production Go2Base.set_posture",
        "unitree_firmware_controller_validated": False,
        "video": str(video),
        "frames": frames,
        "results": results,
        "sdk_events": sdk.events,
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    (output / "trace.json").write_text(json.dumps(rows, indent=2) + "\n")
    return report


def main() -> None:
    """Save physics metrics and a video for all three Go2 posture commands."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.scene.resolve(), args.output.resolve())
    logger.info("Physics report: %s", args.output / "report.json")
    if not all(result["passed"] for result in report["results"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
