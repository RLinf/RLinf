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

"""Unit tests for how ReasoningRunner wires its critic inference worker and validation batches."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from rlinf.runners import reasoning_runner
from rlinf.runners.reasoning_runner import ReasoningRunner


def _make_runner(monkeypatch, *, actor_inference, critic_inference, critic):
    """Build a runner without channels, dataloaders or a metric logger."""
    monkeypatch.setattr(
        reasoning_runner, "Channel", SimpleNamespace(create=lambda name: name)
    )
    monkeypatch.setattr(reasoning_runner, "MetricLogger", lambda cfg: None)
    monkeypatch.setattr(ReasoningRunner, "_build_dataloader", lambda *args: None)
    monkeypatch.setattr(ReasoningRunner, "_set_max_steps", lambda self: None)
    cfg = OmegaConf.create(
        {
            "cluster": {},
            "runner": {},
            "algorithm": {"kl_beta": 0.0, "recompute_logprobs": True},
        }
    )
    return ReasoningRunner(
        cfg,
        SimpleNamespace(is_pipeline=False),
        train_dataset=None,
        val_dataset=None,
        rollout=object(),
        actor_inference=actor_inference,
        actor=object(),
        reward=None,
        critic_inference=critic_inference,
        critic=critic,
    )


def test_critic_inference_follows_critic_inference_not_actor_inference(monkeypatch):
    """Dedicated actor inference alone must not leave the critic without an inference worker."""
    actor_inference, critic = object(), object()
    runner = _make_runner(
        monkeypatch,
        actor_inference=actor_inference,
        critic_inference=None,
        critic=critic,
    )
    assert runner.critic_inference is critic


def test_dedicated_critic_inference_is_used_without_dedicated_actor_inference(
    monkeypatch,
):
    """A dedicated critic inference worker is used even when the actor does inference itself."""
    critic_inference = object()
    runner = _make_runner(
        monkeypatch,
        actor_inference=None,
        critic_inference=critic_inference,
        critic=object(),
    )
    assert runner.critic_inference is critic_inference


@pytest.mark.parametrize(
    ("configured", "expected"), [(3, 3), (None, 6)], ids=["configured", "whole-dataset"]
)
def test_val_rollout_batch_size_is_kept_and_defaults_to_the_dataset(
    configured, expected
):
    """A configured val_rollout_batch_size is the batch size; unset means the whole dataset."""
    runner = SimpleNamespace(
        cfg=OmegaConf.create(
            {
                "data": {
                    "shuffle": False,
                    "num_workers": 0,
                    "rollout_batch_size": 2,
                    "val_rollout_batch_size": configured,
                },
                "algorithm": {},
            }
        )
    )
    ReasoningRunner._build_dataloader(
        runner, list(range(4)), list(range(6)), collate_fn=lambda items: items
    )
    assert runner.val_dataloader.batch_size == expected
