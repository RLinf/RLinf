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

"""DSRL critic reward for an action chunk (see ``_dsrl_chunk_reward``).

The helper is loaded from the source file so the test needs neither Ray nor the FSDP stack.
"""

import ast
import pathlib

import torch

_SRC = (
    pathlib.Path(__file__).resolve().parents[2]
    / "rlinf"
    / "workers"
    / "actor"
    / "fsdp_sac_policy_worker.py"
)


def _load_helper():
    tree = ast.parse(_SRC.read_text())
    node = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_dsrl_chunk_reward"
    )
    ns = {"torch": torch}
    exec(compile(ast.Module([node], []), str(_SRC), "exec"), ns)
    return ns["_dsrl_chunk_reward"]


def test_successful_chunk_is_terminal_whichever_action_succeeds():
    fn = _load_helper()
    # Step-penalty rewards: -1 per action, 0 on the successful action.
    rewards = torch.tensor(
        [
            [0.0, -1.0, -1.0, -1.0, -1.0],  # success on action 1
            [-1.0, -1.0, 0.0, -1.0, -1.0],  # success on action 3
            [-1.0, -1.0, -1.0, -1.0, -1.0],  # no success
        ]
    )
    out = fn(rewards)
    assert out.shape == (3, 1)
    assert out.squeeze(-1).tolist() == [0.0, 0.0, -1.0]


def test_sparse_positive_rewards():
    fn = _load_helper()
    rewards = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0]])
    assert fn(rewards).squeeze(-1).tolist() == [1.0, 0.0]
