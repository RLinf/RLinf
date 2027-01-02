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

import re
import xml.etree.ElementTree as ET
from collections import defaultdict, deque
from collections.abc import Sequence

import numpy as np

#: One joint of a chain: ``(kind, xyz, rpy, axis)``. ``kind`` is ``"rev"`` for a
#: revolute joint and ``"fixed"`` otherwise; ``axis`` is zero for a fixed joint.
UrdfStep = tuple[str, np.ndarray, np.ndarray, np.ndarray]

R2_WAIST_JOINTS = ("J_AnklePitch", "J_Knee", "J_HipPitch", "J_HipRoll", "J_HipYaw")
R2_DEFAULT_TCP_XYZ: tuple[float, float, float] = (0.0, 0.0, 0.122)
R2_DEFAULT_TCP_RPY: tuple[float, float, float] = (0.0, 0.0, -1.57)


def r2_arm_joints(side: str) -> tuple[str, ...]:
    """Return the nominal R2 joint names from the arm mount to the gripper mount."""
    cap = side.capitalize()
    return (
        f"JF_{cap}Arm0",
        *(f"J_{cap}Arm{i}" for i in range(1, 8)),
        f"JF_{cap}Flange",
        f"{side}_kw_ft_joint",
        f"JF_{cap}Gripper",
    )


def make_r2_tcp_step(
    tcp_offset_xyz: Sequence[float] | None = None,
    tcp_offset_rpy: Sequence[float] | None = None,
) -> UrdfStep:
    """Build a fixed gripper-mount-to-TCP step from explicit or default offsets."""
    xyz = np.asarray(
        R2_DEFAULT_TCP_XYZ if tcp_offset_xyz is None else tcp_offset_xyz,
        dtype=np.float64,
    )
    rpy = np.asarray(
        R2_DEFAULT_TCP_RPY if tcp_offset_rpy is None else tcp_offset_rpy,
        dtype=np.float64,
    )
    if xyz.shape != (3,) or not np.all(np.isfinite(xyz)):
        raise ValueError(
            f"R2 tcp_offset_xyz must be 3 finite floats, got {tcp_offset_xyz!r}."
        )
    if rpy.shape != (3,) or not np.all(np.isfinite(rpy)):
        raise ValueError(
            f"R2 tcp_offset_rpy must be 3 finite floats, got {tcp_offset_rpy!r}."
        )
    return ("fixed", xyz.copy(), rpy.copy(), np.zeros(3, dtype=np.float64))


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


def _is_tcp_identifier(name: str) -> bool:
    tokens = [tok for tok in re.split(r"[^a-z0-9]+", name.lower()) if tok]
    return "tcp" in tokens or name.lower().endswith("tcp")


def _joint_to_step(joint: ET.Element) -> UrdfStep:
    origin = joint.find("origin")
    xyz = _vec(None if origin is None else origin.get("xyz"), "0 0 0")
    rpy = _vec(None if origin is None else origin.get("rpy"), "0 0 0")
    if joint.get("type") == "revolute":
        axis = joint.find("axis")
        return (
            "rev",
            xyz,
            rpy,
            _vec(None if axis is None else axis.get("xyz"), "1 0 0"),
        )
    return ("fixed", xyz, rpy, np.zeros(3, dtype=np.float64))


class _UrdfGraph:
    """Indexed parent/child URDF joint tree."""

    def __init__(self, urdf_xml: str) -> None:
        root = ET.fromstring(urdf_xml.encode("utf-8"))
        self.joints: dict[str, ET.Element] = {}
        self.parent_of: dict[str, str] = {}
        self.child_of: dict[str, str] = {}
        self.incoming_by_child: dict[str, str] = {}
        self.outgoing_by_parent: dict[str, list[str]] = defaultdict(list)

        for joint in root.iter("joint"):
            name = joint.get("name")
            if not name:
                continue
            parent = _link_name(joint, name, "parent")
            child = _link_name(joint, name, "child")
            self.joints[name] = joint
            self.parent_of[name] = parent
            self.child_of[name] = child
            self.incoming_by_child[child] = name
            self.outgoing_by_parent[parent].append(name)

    def fixed_path_between(
        self, ancestor_link: str, target_link: str, *, label: str
    ) -> list[str]:
        """Return fixed joints leading from ``ancestor_link`` down to ``target_link``."""
        if ancestor_link == target_link:
            return []
        reversed_names: list[str] = []
        current = target_link
        visited: set[str] = set()
        while current != ancestor_link:
            if current in visited or current not in self.incoming_by_child:
                raise ValueError(
                    f"R2 URDF {label}: link {target_link!r} is not connected to "
                    f"ancestor link {ancestor_link!r}."
                )
            visited.add(current)
            joint_name = self.incoming_by_child[current]
            joint_type = self.joints[joint_name].get("type", "fixed")
            if joint_type != "fixed":
                raise ValueError(
                    f"R2 URDF {label}: expected fixed intermediate joint {joint_name!r}, "
                    f"got type={joint_type!r}."
                )
            reversed_names.append(joint_name)
            current = self.parent_of[joint_name]
        reversed_names.reverse()
        return reversed_names

    def steps_for(self, names: Sequence[str]) -> tuple[UrdfStep, ...]:
        return tuple(_joint_to_step(self.joints[name]) for name in names)

    def find_ee_mount_and_tcp(
        self, side: str, arm7_tip: str
    ) -> tuple[str, tuple[UrdfStep, ...] | None]:
        """Locate the end-effector mount link and any URDF-defined TCP chain under ``arm7_tip``."""
        cap = side.capitalize()
        reachable_links: list[str] = [arm7_tip]
        non_tcp_fixed_children: dict[str, list[str]] = defaultdict(list)
        tcp_joint_by_parent: dict[str, str] = {}
        actuated_mount_links: list[str] = []

        queue: deque[str] = deque([arm7_tip])
        seen: set[str] = {arm7_tip}
        while queue:
            link = queue.popleft()
            has_actuated_child = False
            for j_name in self.outgoing_by_parent.get(link, ()):
                j_elem = self.joints[j_name]
                child = self.child_of[j_name]
                if j_elem.get("type", "fixed") != "fixed":
                    has_actuated_child = True
                    continue
                if _is_tcp_identifier(j_name) or _is_tcp_identifier(child):
                    tcp_joint_by_parent.setdefault(link, j_name)
                    continue
                non_tcp_fixed_children[link].append(j_name)
                if child not in seen:
                    seen.add(child)
                    reachable_links.append(child)
                    queue.append(child)
            if has_actuated_child:
                actuated_mount_links.append(link)

        preferred_mount_joints = (
            f"JF_{cap}Gripper",
            f"JF_{cap}Hand",
            f"{side}_gripper_joint",
            f"{side}_hand_joint",
        )
        mount_link: str | None = None
        for candidate in preferred_mount_joints:
            if candidate in self.joints and self.child_of[candidate] in seen:
                mount_link = self.child_of[candidate]
                break
        if mount_link is None and actuated_mount_links:
            mount_link = actuated_mount_links[0]
        if mount_link is None:
            start_link = arm7_tip
            flange_joint = f"JF_{cap}Flange"
            if flange_joint in self.joints and self.child_of[flange_joint] in seen:
                start_link = self.child_of[flange_joint]
            cursor = start_link
            while len(non_tcp_fixed_children.get(cursor, ())) == 1:
                cursor = self.child_of[non_tcp_fixed_children[cursor][0]]
            mount_link = cursor

        urdf_tcp_steps: tuple[UrdfStep, ...] | None = None
        if mount_link in tcp_joint_by_parent:
            tcp_joint = tcp_joint_by_parent[mount_link]
            urdf_tcp_steps = (_joint_to_step(self.joints[tcp_joint]),)
        else:
            for link in reachable_links:
                if link in tcp_joint_by_parent:
                    try:
                        extra = self.fixed_path_between(
                            mount_link, link, label=f"{side} tcp"
                        )
                    except ValueError:
                        continue
                    tcp_joint = tcp_joint_by_parent[link]
                    urdf_tcp_steps = self.steps_for([*extra, tcp_joint])
                    break
        return mount_link, urdf_tcp_steps


def _parse_r2_urdf_graph(
    urdf_xml: str,
) -> tuple[
    tuple[UrdfStep, ...],
    dict[str, tuple[UrdfStep, ...]],
    dict[str, tuple[UrdfStep, ...] | None],
]:
    graph = _UrdfGraph(urdf_xml)
    for name in R2_WAIST_JOINTS:
        if name not in graph.joints:
            raise ValueError(
                f"R2 URDF has no waist joint {name!r}; "
                f"expected {list(R2_WAIST_JOINTS)}."
            )

    waist_joint_names: list[str] = [R2_WAIST_JOINTS[0]]
    cur_link = graph.child_of[R2_WAIST_JOINTS[0]]
    for name in R2_WAIST_JOINTS[1:]:
        waist_joint_names.extend(
            graph.fixed_path_between(
                cur_link, graph.parent_of[name], label=f"waist joint {name!r}"
            )
        )
        waist_joint_names.append(name)
        cur_link = graph.child_of[name]
    waist_top = cur_link
    waist_steps = graph.steps_for(waist_joint_names)

    arms: dict[str, tuple[UrdfStep, ...]] = {}
    urdf_tcps: dict[str, tuple[UrdfStep, ...] | None] = {}
    for side in ("left", "right"):
        cap = side.capitalize()
        rev_names = tuple(f"J_{cap}Arm{i}" for i in range(1, 8))
        for r_name in rev_names:
            joint = graph.joints.get(r_name)
            if joint is None:
                raise ValueError(
                    f"R2 URDF has no {side} arm joint {r_name!r}; "
                    f"expected {list(rev_names)}."
                )
            if joint.get("type") != "revolute":
                raise ValueError(
                    f"R2 URDF joint {r_name!r} must be 'revolute', "
                    f"got {joint.get('type')!r}."
                )

        arm_joint_names: list[str] = []
        cur_link = waist_top
        for r_name in rev_names:
            arm_joint_names.extend(
                graph.fixed_path_between(
                    cur_link,
                    graph.parent_of[r_name],
                    label=f"{side} arm joint {r_name!r}",
                )
            )
            arm_joint_names.append(r_name)
            cur_link = graph.child_of[r_name]

        mount_link, tcp_steps = graph.find_ee_mount_and_tcp(side, cur_link)
        arm_joint_names.extend(
            graph.fixed_path_between(
                cur_link, mount_link, label=f"{side} end-effector mount"
            )
        )
        arms[side] = graph.steps_for(arm_joint_names)
        urdf_tcps[side] = tcp_steps

    return waist_steps, arms, urdf_tcps


def parse_r2_urdf_chains(
    urdf_xml: str,
) -> tuple[tuple[UrdfStep, ...], dict[str, tuple[UrdfStep, ...]]]:
    """Extract the waist chain and both arm chains (up to the EE mount) from an R2 URDF.

    Traverses the URDF parent/child link graph from ``waist_top`` through
    ``J_{Side}Arm1..7`` to each arm's end-effector mount without assuming
    optional intermediate fixed joints such as wrist FT sensors.
    """
    waist, arms, _ = _parse_r2_urdf_graph(urdf_xml)
    return waist, arms


def resolve_r2_urdf_kinematics(
    urdf_xml: str,
    *,
    tcp_offset_xyz: Sequence[float] | None = None,
    tcp_offset_rpy: Sequence[float] | None = None,
) -> tuple[tuple[UrdfStep, ...], dict[str, tuple[UrdfStep, ...]]]:
    """Extract waist and full arm-to-TCP chains from ``urdf_xml``.

    Precedence for the mount-to-TCP transform of each arm:
    1. Explicit ``tcp_offset_xyz`` / ``tcp_offset_rpy`` override when supplied;
    2. A TCP fixed joint defined in ``urdf_xml`` on that arm (or on the sibling
       arm when the URDF defines a TCP frame on only one side);
    3. The default R2 gripper TCP offset (``0.122`` m along +Z, ``-1.57`` rad yaw).
    """
    waist, arms, urdf_tcps = _parse_r2_urdf_graph(urdf_xml)
    explicit_override = tcp_offset_xyz is not None or tcp_offset_rpy is not None
    explicit_step = (
        make_r2_tcp_step(tcp_offset_xyz, tcp_offset_rpy) if explicit_override else None
    )
    shared_urdf_tcp = urdf_tcps["right"] or urdf_tcps["left"]
    default_step = make_r2_tcp_step()

    full_arms: dict[str, tuple[UrdfStep, ...]] = {}
    for side, chain in arms.items():
        if explicit_step is not None:
            tcp_tail: tuple[UrdfStep, ...] = (explicit_step,)
        elif urdf_tcps[side] is not None:
            tcp_tail = urdf_tcps[side]
        elif shared_urdf_tcp is not None:
            tcp_tail = shared_urdf_tcp
        else:
            tcp_tail = (default_step,)
        full_arms[side] = (*chain, *tcp_tail)
    return waist, full_arms
