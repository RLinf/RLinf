# Copyright 2027 The RLinf Authors.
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

"""Tests for the rule-based rewards."""

import pytest

pytest.importorskip("latex2sympy2")
pytest.importorskip("word2number")
pytest.importorskip("regex")
OmegaConf = pytest.importorskip("omegaconf").OmegaConf

from rlinf.algorithms.rewards.math import MathReward  # noqa: E402


@pytest.fixture(scope="module")
def math_reward() -> MathReward:
    return MathReward(OmegaConf.create({}))


@pytest.mark.parametrize(
    ("response", "reference", "expected"),
    [
        (r"\boxed{5}", r"\boxed{5}", 1.0),
        (r"\boxed{500}", r"\boxed{5}", -1.0),
        (r"\boxed{0.05}", r"\boxed{5}", -1.0),
        (r"\boxed{100}", r"\boxed{1}", -1.0),
        (r"\boxed{0.01}", r"\boxed{1}", -1.0),
        (r"\boxed{0.05\%}", r"\boxed{5}", -1.0),
        (r"\boxed{(500, 2)}", r"\boxed{(5, 2)}", -1.0),
        (r"\boxed{50\%}", r"\boxed{50}", 1.0),
        (r"\boxed{50\%}", r"\boxed{0.5}", 1.0),
        (r"\boxed{0.5}", r"\boxed{50\%}", 1.0),
        (r"\boxed{500\%}", r"\boxed{5}", 1.0),
        (r"\boxed{50\text{ percent}}", r"\boxed{0.5}", 1.0),
        (r"\boxed{50 \text{ percentage points}}", r"\boxed{0.5}", 1.0),
    ],
)
def test_math_reward_scales_by_100_only_for_percent_signs(
    math_reward: MathReward, response: str, reference: str, expected: float
) -> None:
    assert math_reward.get_reward([response], [[reference]]) == [expected], (
        f"expected reward {expected} for {response!r} against {reference!r}"
    )
