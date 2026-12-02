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

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from rlinf.agents.embodied.protocol import InvalidAction, parse_action
from rlinf.algorithms.pear_score_centering import score_centering_correction
from rlinf.envs.sim.libero.vlm_controller import (
    ActionProgress,
    apply_deltas,
    gripper_command,
    matrix_to_rpy,
    native_grip_direction,
    pd_offsets,
    rpy_to_matrix,
)
from rlinf.envs.sim.libero.vlm_controller import (
    execute_action as execute_libero_action,
)
from rlinf.envs.sim.robodojo.vlm_action import execute_action, validate_action


def _action_text(**arm):
    values = {"x": 0, "y": 0, "z": 0, "roll": 0, "pitch": 0, "yaw": 0, **arm}
    return (
        "thinking</think>\n```json\n"
        '{"arm": {"x": %s, "y": %s, "z": %s, "roll": %s, "pitch": %s, "yaw": %s}, '
        '"gripper": {"width": 1.0}}\n```'
        % tuple(values[name] for name in ("x", "y", "z", "roll", "pitch", "yaw"))
    )


def test_json_action_uses_the_last_block_after_thinking():
    text = '```json\n{"arm": {}}\n```</think>\n' + _action_text(z=0.3)
    action = parse_action(text)
    assert action["arm"]["z"] == 0.3


@pytest.mark.parametrize(
    "text",
    [
        "no json here",
        '```json\n{"arm": {"x": 0, "y": 0, "z": 0, "roll": 0, "pitch": 0, "yaw": 0}, '
        '"gripper": {"width": NaN}}\n```',
        '```json\n{"arm": {"x": 0, "y": 0, "z": 0, "roll": 0, "pitch": 0, "yaw": 0, '
        '"extra": 1}, "gripper": {"width": 0}}\n```',
        '```json\n{"arm": {"x": 0, "y": 0, "z": 0, "roll": 0, "pitch": 0, "yaw": 0}, '
        '"gripper": {"width": true}}\n```',
        '```json\n{"arm": {"x": 0, "y": 0, "z": 0, "roll": 0, "pitch": 0, "yaw": 0}, '
        '"gripper": {}}\n```',
    ],
)
def test_invalid_json_is_not_a_zero_motion(text):
    with pytest.raises(InvalidAction):
        parse_action(text)


def test_relative_pose_and_gripper_semantics():
    measured = {"x": 1.0, "y": 2.0, "z": 3.0, "roll": 0.1, "pitch": 0.2, "yaw": 0.3}
    action = parse_action(_action_text(x=0.5, yaw=-0.1))
    targets = apply_deltas(measured, action)
    assert targets["x"] == pytest.approx(1.5)
    assert targets["yaw"] == pytest.approx(0.2)
    assert gripper_command(1.0) == 1.0
    assert gripper_command(-0.2) == -1.0
    assert gripper_command(0.0) is None
    matrix = rpy_to_matrix(torch.tensor([0.2, -0.3, 0.4]).numpy())
    assert matrix_to_rpy(matrix).tolist() == pytest.approx([0.2, -0.3, 0.4])


def test_pd_grip_and_stall():
    offsets = pd_offsets(
        np.array([0.015, 0.0, 0.0]),
        np.zeros(3),
        np.zeros(3),
        np.zeros(3),
    )
    assert offsets[0] == pytest.approx(1.0)
    braking = pd_offsets(
        np.array([0.04, 0.0, 0.0]),
        np.zeros(3),
        np.array([1.0, 0.0, 0.0]),
        np.zeros(3),
    )
    assert braking[0] == pytest.approx(0.0)
    assert native_grip_direction(0.0, gripper_command(1.0)) == -1.0
    assert native_grip_direction(0.0, gripper_command(-1.0)) == 1.0
    assert native_grip_direction(0.0, gripper_command(0.0)) == 0.0
    reached = ActionProgress()
    assert (
        reached.update(
            pos_err=0.0,
            rot_err=0.0,
            is_slow=True,
            fingers_done=True,
            opening_reached=True,
        )
        == "reached"
    )
    blocked = ActionProgress()
    for _ in range(2):
        assert (
            blocked.update(
                pos_err=0.1,
                rot_err=0.0,
                is_slow=True,
                fingers_done=True,
                opening_reached=True,
            )
            is None
        )
    assert (
        blocked.update(
            pos_err=0.1,
            rot_err=0.0,
            is_slow=True,
            fingers_done=True,
            opening_reached=True,
        )
        == "stopped"
    )
    assert execute_libero_action(None, None, native_budget=10)["outcome"] == "parse"


def test_score_centering_is_zero_when_the_heads_match():
    logprobs = torch.log(torch.tensor([[0.2, 0.3], [0.4, 0.1]]))
    correction, _, _ = score_centering_correction(logprobs, logprobs)
    assert correction.tolist() == pytest.approx([0.0, 0.0])


def test_robodojo_schema_is_validated_but_not_executed():
    action = {
        part: dict.fromkeys(("x", "y", "z", "roll", "pitch", "yaw"), 0.0)
        if "arm" in part
        else {"width": 0.0}
        for part in ("left_arm", "right_arm", "left_gripper", "right_gripper")
    }
    assert validate_action(action)["left_gripper"]["width"] == 0.0
    with pytest.raises(NotImplementedError):
        execute_action(action)


def test_qwen3_8_install_target_pins_the_supported_stack():
    root = Path(__file__).resolve().parents[2]
    script = (root / "requirements" / "install.sh").read_text()
    requirements = (
        root / "requirements" / "embodied" / "models" / "qwen3_8.txt"
    ).read_text()
    sglang_cu13 = (
        root / "requirements" / "agentic" / "sglang_0.5.22_cu13.txt"
    ).read_text()
    sglang_common = (
        root / "requirements" / "agentic" / "sglang_0.5.22_common.txt"
    ).read_text()
    assert "qwen3_8" in script
    assert "install_qwen3_8_model" in script
    assert "torch==2.14.1" in script or 'expected_torch="2.14.1"' in script
    assert "sglang==0.5.22" in script or 'expected_sglang="0.5.22"' in script
    assert (
        "transformers==5.19.0" in script or 'expected_transformers="5.19.0"' in script
    )
    assert "sglang==0.5.22" in sglang_cu13
    assert "transformers==5.19.0" in sglang_common
    assert "qwen-vl-utils==0.0.14" in requirements
    assert "flash-linear-attention==0.5.2" in requirements
    assert math.isfinite(1.0)


def test_vlm_policy_stage_configs_compose():
    from hydra import compose, initialize_config_dir

    config_dir = (
        Path(__file__).resolve().parents[2] / "examples" / "embodiment" / "config"
    )
    expected = {
        "libero_gso_grpo_pear_sglang": ("libero_gso", 8, "libero", 8),
        "libero_spatial_grpo_pear_sglang_a100_4node": (
            "libero_spatial",
            8,
            "libero",
            16,
        ),
        "libero_gso_grpo_pear_sglang_paper": ("libero_gso", 8, "libero", 128),
        "libero_10_grpo_pear_stage2": ("libero_all", 8, "libero", 8),
        "pear_stage3_libero_robodojo": ("libero_all", 8, "robodojo", 8),
    }
    for name, values in expected.items():
        with initialize_config_dir(config_dir=str(config_dir), version_base=None):
            cfg = compose(config_name=name)
        assert (
            cfg.data.task_suite_name,
            cfg.algorithm.group_size,
            cfg.actor.model.embodiment,
            cfg.data.rollout_batch_size,
        ) == values
        assert cfg.runner.async_mode is True
        assert cfg.session_server.enable is True
        assert cfg.session_server.merge_continuous_turns is True
        assert cfg.session_server.engine_streaming_session is True
        assert cfg.session_server.topk_log_probs == 32
        assert cfg.algorithm.pear.score_centering is True
        assert cfg.data.pixel_dtype == "bf16"
        assert cfg.tools.embodied_env.reset_gripper_open is True
        assert cfg.tools.embodied_env.seed == 7
        assert list(cfg.rollout.sglang.fp32_modules) == ["visual", "A_log"]
        assert cfg.actor.optim.adam_beta2 == 0.999
        assert cfg.actor.optim.weight_decay == 0.01
        assert cfg.rollout.rollout_backend == "sglang"
        assert cfg.rollout.sglang.backend_type == "server"
        assert cfg.rollout.sglang.attention_backend is None
        assert cfg.rollout.sglang.max_mamba_cache_size == 256
        assert cfg.rollout.router.policy == "manual"
        assert cfg.algorithm.adv_type == "grpo_dynamic"
        assert cfg.algorithm.loss_type == "pear_reinforce"
        assert cfg.algorithm.recompute_logprobs is False
        assert (
            cfg.algorithm.down_sampling.down_sampling_config.reject_equal_reward is True
        )
