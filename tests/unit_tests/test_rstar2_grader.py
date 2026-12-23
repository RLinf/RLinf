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

"""Tests for the rstar2 prime_math grader."""

import importlib.util
from pathlib import Path

import pytest

_GRADER_PATH = (
    Path(__file__).resolve().parents[2]
    / "rlinf/algorithms/rewards/rstar2/fused_compute_score/prime_math/grader.py"
)


@pytest.fixture(scope="module")
def grader():
    spec = importlib.util.spec_from_file_location("rstar2_prime_grader", _GRADER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _touch_payload(path: Path) -> str:
    # Built from chr() so the text has no underscores or quotes the grader strips.
    return (
        "exec(chr(95)*2+'import'+chr(95)*2+\"('os').system\""
        f"+chr(40)+chr(39)+'touch {path}'+chr(39)+chr(41))"
    )


def test_math_equal_does_not_execute_model_output(grader, tmp_path_factory):
    """Model-authored answers must be graded without being evaluated as code."""
    # The grader splits on underscores first, so the proof path must not have any.
    tmp_path = tmp_path_factory.getbasetemp()
    pi_proof = tmp_path / "proof-pi.txt"
    grader.math_equal(f"{_touch_payload(pi_proof)} or 2\\pi", "6.283185307179586")
    assert not pi_proof.exists()

    pmatrix_proof = tmp_path / "proof-pmatrix.txt"
    grader.math_equal(
        f"[{_touch_payload(pmatrix_proof)}]", "\\begin{pmatrix}1\\\\2\\end{pmatrix}"
    )
    assert not pmatrix_proof.exists()

    assert grader.math_equal("2\\pi", "6.283185307179586")
