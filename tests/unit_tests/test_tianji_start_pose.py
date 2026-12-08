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

"""Check collection start validation without opening the robot."""

import numpy as np

import pytest
from rlinf.robotics.parts.tianji.start_pose import CollectionStartPose

# Recorded frame zero of episode_000005 in collection 20261204-172923.
REFERENCE = [
    [0.189574689, 0.268116295, -0.368153542, -0.000121415, 0.000383905, -0.511457443],
    [0.189568520, -0.267254233, -0.366884619, -0.000133378, -0.003708842, 0.516149700],
]


def test_collection_start_accepts_joint_preset_and_wrapped_rpy():
    # Offline FK of the original 14-joint FRONT preset with the collection tools.
    actual = np.array(
        [
            [0.189037, 0.267523, -0.367715, 0.0, 0.0, -0.5162],
            [0.189037, -0.267523, -0.367715, 0.0, 0.0, 0.5162],
        ]
    )
    actual[1, 5] += 2 * np.pi
    CollectionStartPose(REFERENCE).check(actual.ravel())


@pytest.mark.parametrize(
    "right_pose",
    [
        # The 13:44 evaluation held this right TCP before calling the policy.
        [0.2916, -0.1985, -0.4037, -0.0916, 0.6719, 0.754],
        # Episode 000010 began with the right arm away from the other takes.
        [0.306289, -0.259449, -0.323869, -0.081101, 0.139662, 0.769403],
    ],
)
def test_collection_start_rejects_displaced_right_arm(right_pose):
    actual = np.array(REFERENCE)
    actual[1] = right_pose
    with pytest.raises(RuntimeError, match=r"right .*mm / .*deg, measured"):
        CollectionStartPose(REFERENCE).check(actual)


@pytest.mark.parametrize(("axis", "increment"), [(0, 0.011), (5, np.deg2rad(3.1))])
def test_collection_start_checks_each_error_independently(axis, increment):
    actual = np.array(REFERENCE)
    actual[0, axis] += increment
    with pytest.raises(RuntimeError, match="left"):
        CollectionStartPose(REFERENCE).check(actual)


@pytest.mark.parametrize("bad", [np.zeros((3, 4)), np.full((2, 6), np.nan)])
def test_collection_start_rejects_invalid_inputs(bad):
    with pytest.raises(ValueError):
        CollectionStartPose(bad)
    with pytest.raises(ValueError):
        CollectionStartPose(REFERENCE).check(bad)
