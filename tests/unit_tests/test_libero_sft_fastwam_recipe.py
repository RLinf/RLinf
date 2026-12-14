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

"""Unit tests for the fastwam SFT recipe batch configuration.

The recipe doubles the per-rank micro-batch from 16 to 32 and pays for the
extra activation memory with gradient checkpointing. These tests pin the
landed values and the batch-divisibility invariant the SFT worker asserts,
so a later recipe edit cannot silently break the combination.
"""

from __future__ import annotations

from pathlib import Path

from omegaconf import OmegaConf

RECIPE_PATH = (
    Path(__file__).resolve().parents[2]
    / "examples"
    / "sft"
    / "config"
    / "libero_sft_fastwam.yaml"
)


def _load_actor_cfg():
    """Load the actor block of the shipped fastwam SFT recipe."""
    return OmegaConf.load(RECIPE_PATH).actor


class TestFastwamSftRecipeBatchConfig:
    """The doubled micro-batch plus gradient checkpointing combination."""

    def test_doubles_micro_batch_with_checkpointing(self):
        """The recipe lands micro 32, global 256, and checkpointing on."""
        actor = _load_actor_cfg()
        assert actor.micro_batch_size == 32
        assert actor.global_batch_size == 256
        assert actor.fsdp_config.gradient_checkpointing is True

    def test_global_batch_stays_divisible(self):
        """global % (micro * world_size) == 0 for common single-node shapes."""
        actor = _load_actor_cfg()
        for world_size in (1, 2, 4, 8):
            assert actor.global_batch_size % (actor.micro_batch_size * world_size) == 0

    def test_no_gradient_accumulation_at_eight_ranks(self):
        """The recipe keeps one accumulation step per optimizer step."""
        actor = _load_actor_cfg()
        assert actor.global_batch_size // actor.micro_batch_size // 8 == 1
