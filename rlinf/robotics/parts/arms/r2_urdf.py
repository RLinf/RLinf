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

"""Kinematic chains of the Robbyant R2 as published in its URDF."""

from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np

#: One joint of a chain: ``(kind, xyz, rpy, axis)``. ``kind`` is ``"rev"`` for a
#: revolute joint and ``"fixed"`` otherwise; ``axis`` is zero for a fixed joint.
UrdfStep = tuple[str, np.ndarray, np.ndarray, np.ndarray]

R2_WAIST_JOINTS = ("J_AnklePitch", "J_Knee", "J_HipPitch", "J_HipRoll", "J_HipYaw")


def r2_arm_joints(side: str) -> tuple[str, ...]:
    """Return the joint names from the arm mount to the gripper mount, in order."""
    cap = side.capitalize()
    return (
        f"JF_{cap}Arm0",
        *(f"J_{cap}Arm{i}" for i in range(1, 8)),
        f"JF_{cap}Flange",
        f"{side}_kw_ft_joint",
        f"JF_{cap}Gripper",
    )


def _vec(text: str | None, default: str) -> np.ndarray:
    return np.array([float(x) for x in (text or default).split()], dtype=np.float64)


def _link_name(joint: ET.Element, joint_name: str, tag: str) -> str:
    element = joint.find(tag)
    link = None if element is None else element.get("link")
    if not link:
        raise ValueError(
            f"R2 URDF joint {joint_name!r} is missing a <{tag} link='...'/> element."
        )
    return link


def _chain(
    joints: dict[str, ET.Element], names: tuple[str, ...]
) -> tuple[UrdfStep, ...]:
    steps: list[UrdfStep] = []
    previous_link: str | None = None
    for name in names:
        joint = joints.get(name)
        if joint is None:
            raise ValueError(
                f"R2 URDF has no joint {name!r}; expected the chain {list(names)}."
            )
        parent = _link_name(joint, name, "parent")
        if previous_link is not None and parent != previous_link:
            raise ValueError(
                f"R2 URDF joint {name!r} hangs from link {parent!r}, "
                f"expected {previous_link!r}."
            )
        previous_link = _link_name(joint, name, "child")
        origin = joint.find("origin")
        xyz = _vec(None if origin is None else origin.get("xyz"), "0 0 0")
        rpy = _vec(None if origin is None else origin.get("rpy"), "0 0 0")
        if joint.get("type") == "revolute":
            axis = joint.find("axis")
            steps.append(
                (
                    "rev",
                    xyz,
                    rpy,
                    _vec(None if axis is None else axis.get("xyz"), "1 0 0"),
                )
            )
        else:
            steps.append(("fixed", xyz, rpy, np.zeros(3, dtype=np.float64)))
    return tuple(steps)


def parse_r2_urdf_chains(
    urdf_xml: str,
) -> tuple[tuple[UrdfStep, ...], dict[str, tuple[UrdfStep, ...]]]:
    """Extract the waist chain and both arm chains from an R2 URDF.

    Args:
        urdf_xml: URDF document text, as published on ``/robot_description``.

    Returns:
        ``(waist, arms)``. ``waist`` runs from ``base_link`` through the five
        waist joints; ``arms`` maps ``"left"`` and ``"right"`` to the chain from
        the top of the waist to the gripper mount.

    Raises:
        ValueError: If a joint is missing or the chains are not connected.
    """
    root = ET.fromstring(urdf_xml.encode("utf-8"))
    joints = {j.get("name"): j for j in root.iter("joint")}
    waist = _chain(joints, R2_WAIST_JOINTS)
    waist_top = _link_name(joints[R2_WAIST_JOINTS[-1]], R2_WAIST_JOINTS[-1], "child")
    arms: dict[str, tuple[UrdfStep, ...]] = {}
    for side in ("left", "right"):
        names = r2_arm_joints(side)
        mount = (
            _link_name(joints[names[0]], names[0], "parent")
            if names[0] in joints
            else None
        )
        if mount is not None and mount != waist_top:
            raise ValueError(
                f"R2 URDF {side} arm mounts on link {mount!r}, "
                f"expected the waist top {waist_top!r}."
            )
        arms[side] = _chain(joints, names)
    return waist, arms
