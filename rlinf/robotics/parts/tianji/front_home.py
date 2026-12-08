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

"""Plan the CCS-680's joint-space approach to the original PICO front preset."""

from __future__ import annotations

import hashlib
import threading
from itertools import combinations
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from ._kinematics import MarvinKinematics
from ._types import rotation_errors_rad

if TYPE_CHECKING:
    import mujoco


# Original xr_marvin_teleop/control/postures.py, SDK order A1..7 then B1..7.
FRONT = np.deg2rad(
    [
        122,
        -60,
        -87,
        -115,
        69.074,
        -14.412,
        11.273,
        -122,
        -60,
        87,
        -115,
        -69.074,
        -14.412,
        -11.273,
    ]
)
_REAR = np.deg2rad(
    [
        3.4959,
        26.7433,
        130.9725,
        -97.3018,
        129.3317,
        38.7354,
        4.0608,
        -3.4959,
        26.7433,
        -130.9725,
        -97.3018,
        -129.3317,
        38.7354,
        -4.0608,
    ]
)
FRONT.setflags(write=False)


# SHA-256 of the compiled vertices and triangles of the stock CCS-680 collision
# meshes, in little-endian float32/int32 order. Unrecognized meshes use the hull.
_ELBOW_MESHES = {
    "Link3_R": "ba4dd5b3f73e213729851cf57ca6e247b7faf2f708a7d99d3e0997c4c963a3f7",
    "Link5_R": "ba708070a57471ce5f34eeed336873d2e24ebc0690f80f7c3a92c00fe8f52a48",
}


def _housing_sections(
    vertices: np.ndarray, faces: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Enclose the entire closed housing in 20 slightly padded boxes."""
    triangles = vertices[faces].astype(np.float64)
    axis = int(np.argmax(np.ptp(vertices, axis=0)))
    heights = triangles[:, :, axis]
    edges = np.linspace(float(heights.min()), float(heights.max()), 21)
    face_low, face_high = heights.min(axis=1), heights.max(axis=1)
    centers, half_sizes = [], []
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        # All vertices of every triangle touching this slab bound its full
        # clipped surface, and hence the solid cross section in the slab.
        corners = triangles[(face_low <= high) & (face_high >= low)].reshape(-1, 3)
        lower, upper = corners.min(axis=0), corners.max(axis=0)
        lower[axis], upper[axis] = low, high
        centers.append((lower + upper) / 2)
        half_sizes.append((upper - lower) / 2 + 0.0001)
    return np.asarray(centers), np.asarray(half_sizes)


def _housing_gap(
    data: mujoco.MjData,
    sections: dict[int, tuple[np.ndarray, np.ndarray]],
    a: int,
    b: int,
) -> float:
    """Conservative lower bound on the distance between two unions of boxes."""
    axes_a, axes_b = (data.geom_xmat[g].reshape(3, 3) for g in (a, b))
    centers_a, sizes_a = sections[a]
    centers_b, sizes_b = sections[b]
    world_a = centers_a @ axes_a.T + data.geom_xpos[a]
    world_b = centers_b @ axes_b.T + data.geom_xpos[b]
    directions = np.concatenate((axes_a.T, axes_b.T))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    delta = world_b[None, :, :] - world_a[:, None, :]
    radius_a = sizes_a @ np.abs(axes_a.T @ directions.T)
    radius_b = sizes_b @ np.abs(axes_b.T @ directions.T)
    gaps = np.abs(delta @ directions.T) - radius_a[:, None, :] - radius_b[None, :, :]
    # A single separating axis certifies a box pair. Every pair must clear.
    return float(gaps.max(axis=2).min())


class FrontHome:
    """Check planned and measured configurations against the station meshes."""

    def __init__(self, model_path: str) -> None:
        import mujoco

        self.mj = mujoco
        self.model = model = mujoco.MjModel.from_xml_path(
            str(Path(model_path).resolve())
        )
        self.data = mujoco.MjData(model)
        ids = [model.joint(f"Joint{j}_{s}").id for s in ("L", "R") for j in range(1, 8)]
        self.addresses = model.jnt_qposadr[ids]
        self.limits = model.jnt_range[ids]
        links = []
        for side in ("L", "R"):
            for link in range(1, 8):
                body = model.body(f"Link{link}_{side}").id
                for geom in np.flatnonzero(model.geom_bodyid == body):
                    if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH:
                        links.append((int(geom), side, link))
        self._elbow_sections = {}
        for geom, side, link in links:
            if side != "R" or link not in (3, 5):
                continue
            mesh = model.mesh(int(model.geom_dataid[geom]))
            name = f"Link{link}_R"
            if mesh.name != name:
                continue
            mesh_id = mesh.id
            vertex = model.mesh_vertadr[mesh_id]
            face = model.mesh_faceadr[mesh_id]
            vertices = model.mesh_vert[vertex : vertex + model.mesh_vertnum[mesh_id]]
            faces = model.mesh_face[face : face + model.mesh_facenum[mesh_id]]
            digest = hashlib.sha256(vertices.astype("<f4", copy=False).tobytes())
            digest.update(faces.astype("<i4", copy=False).tobytes())
            if digest.hexdigest() == _ELBOW_MESHES[name]:
                self._elbow_sections[geom] = _housing_sections(vertices, faces)
        self.pairs = []
        for (a, side, i), (b, other, j) in combinations(links, 2):
            if side == other:
                # Adjacent housings share pivots. The bare Link5/7 wrist shells
                # also overlap by design; still check the gripper against Link5.
                if j - i < 2 or (i == 5 and j == 7 and not model.geom(b).name):
                    continue
            self.pairs.append((a, b))
        obstacles = [
            model.geom(name).id
            for name in (
                "stand",
                "stand_base",
                "floor",
                "left_base_visual",
                "right_base_visual",
            )
        ]
        self.pairs.extend((g, o) for g, _, j in links if j >= 3 for o in obstacles)
        # The model fingers are fixed. Allow additional space for the physical jaws.
        self.clearances = [
            0.015 + 0.045 * sum("finger_visual" in model.geom(g).name for g in (a, b))
            for a, b in self.pairs
        ]

    def check(self, joints: np.ndarray) -> None:
        """Reject joint-limit violations and insufficient modeled clearances."""
        if joints.shape != (14,) or not np.isfinite(joints).all():
            raise ValueError("Tianji front home needs 14 finite measured joints")
        if np.any(joints < self.limits[:, 0]) or np.any(joints > self.limits[:, 1]):
            raise ValueError(
                "Tianji front home: joint outside the station model limits"
            )
        self.data.qpos[self.addresses] = joints
        self.mj.mj_forward(self.model, self.data)
        for (a, b), margin in zip(self.pairs, self.clearances, strict=True):
            gap = self.mj.mj_geomDistance(
                self.model, self.data, a, b, margin + 0.001, None
            )
            if (
                0 < gap < margin
                and a in self._elbow_sections
                and b in self._elbow_sections
            ):
                # The whole convex hull fills the stock elbow housing's recess.
                # Only certify positive gaps; keep the original contact rejection.
                refined = _housing_gap(self.data, self._elbow_sections, a, b)
                if np.isfinite(refined):
                    gap = max(gap, refined)
            if not np.isfinite(gap) or gap < margin:
                names = [
                    self.model.geom(g).name
                    or self.model.body(self.model.geom_bodyid[g]).name
                    for g in (a, b)
                ]
                raise RuntimeError(
                    f"Tianji front home: {names[0]} / {names[1]} clearance "
                    f"{gap * 1000:.1f} mm below {margin * 1000:.0f} mm"
                )

    def plan(
        self,
        kinematics: MarvinKinematics,
        start: np.ndarray,
        period: float,
        stop: threading.Event,
    ) -> np.ndarray:
        """Check each arm's front/rear score and every synchronized return setpoint."""
        self.check(start)
        for side, name in enumerate(("left", "right")):
            span = slice(7 * side, 7 * side + 7)
            actual = kinematics.fk_world(side, start[span])
            scores = []
            for ref in (FRONT, _REAR):
                goal = kinematics.fk_world(side, ref[span])
                distance = np.linalg.norm(goal[:3, 3] - actual[:3, 3])
                angle = rotation_errors_rad(goal[:3, :3], actual[:3, :3])
                scores.append(0.7 * distance / 0.25 + 0.3 * angle / (np.pi / 2))
            if not scores[0] < scores[1]:
                raise RuntimeError(
                    f"Tianji {name} arm is not in the front workspace; reposition before collection"
                )

        return self._plan_segment(start, FRONT, period, stop, speed_deg_s=8.0)

    @staticmethod
    def check_policy_view_tcp(origin: np.ndarray, actual: np.ndarray) -> None:
        """Restrict the right TCP sweep relative to the collection preset."""
        distance = np.linalg.norm(origin[:3, 3] - actual[:3, 3])
        angle = np.rad2deg(rotation_errors_rad(origin[:3, :3], actual[:3, :3]))
        if not (distance <= 0.005 and angle <= 12.0):
            raise ValueError(
                f"Tianji policy view TCP excursion {distance * 1000:.2f} mm, "
                f"{angle:.2f} deg exceeds the 5 mm / 12 deg envelope"
            )

    def plan_policy_view(
        self,
        kinematics: MarvinKinematics,
        right_joints_deg: list[float],
        period: float,
        stop: threading.Event,
    ) -> np.ndarray:
        """Plan a slow right-wrist adjustment from the fixed collection joints."""
        right = np.deg2rad(np.asarray(right_joints_deg, dtype=float))
        if right.shape != (7,) or not np.isfinite(right).all():
            raise ValueError(
                "Tianji policy view requires seven finite right joint angles"
            )
        if np.any(np.abs(right - FRONT[7:]) > np.deg2rad(10.0) + 1e-12):
            raise ValueError("Tianji policy view exceeds 10 deg from the front preset")
        goal = np.concatenate((FRONT[:7], right))
        path = self._plan_segment(FRONT, goal, period, stop, speed_deg_s=2.0)
        origin = kinematics.fk_world(1, FRONT[7:])
        for q in path:
            if stop.is_set():
                raise InterruptedError("Tianji policy view cancelled during path check")
            self.check_policy_view_tcp(origin, kinematics.fk_world(1, q[7:]))
        return path

    def _plan_segment(
        self,
        start: np.ndarray,
        goal: np.ndarray,
        period: float,
        stop: threading.Event,
        *,
        speed_deg_s: float,
    ) -> np.ndarray:
        # Quintic blending peaks at 1.875 times the mean velocity.
        distance = float(np.max(np.abs(goal - start)))
        duration = max(1.0, 1.875 * distance / np.deg2rad(speed_deg_s))
        phase = np.linspace(0, 1, int(np.ceil(duration / period)) + 1)
        blend = phase**3 * (10 - 15 * phase + 6 * phase**2)
        path = start + blend[:, None] * (goal - start)
        path[-1] = goal
        for q in path:
            if stop.is_set():
                raise InterruptedError("Tianji front home cancelled during path check")
            self.check(q)
        return path
