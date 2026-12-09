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

"""Unit tests for the unified RLT (Phase 1 + Phase 2) refactoring."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from rlinf.algorithms.rlt.data.replay import RLTReplayService
from rlinf.algorithms.rlt.data.subsampling import (
    expand_env_subsampled_transitions,
    substep_obs_indices,
)
from rlinf.algorithms.rlt.data.transition import (
    RLT_SUBSTEP_PREFIX,
    resolve_bootstrap_mask_source,
    resolve_chunk_subsample_stride,
    use_per_step_transition_replay,
)
from rlinf.algorithms.rlt.learners.ac import RLTACAlgorithm
from rlinf.algorithms.rlt.learners.td3 import RLTTD3Algorithm
from rlinf.algorithms.rlt.rollout.route import (
    RLTRouteContext,
    UnifiedRLTRoute,
    build_rlt_route,
)
from rlinf.data.schema.embodied_types import (
    EnvPart,
    EnvTransition,
    Trajectory,
    TrajectoryKey,
    TrajectorySource,
)
from rlinf.models.embodiment.mlp_policy.flex_rlt_mlp_policy import FlexRLTMLPPolicy
from rlinf.models.embodiment.mlp_policy.heads import (
    DeterministicMLPActor,
    FixedStdMLPActor,
)


class _MemoryReplayBuffer:
    def __init__(self) -> None:
        self.trajectories: list[Trajectory] = []

    def add_trajectories(self, trajectories: list[Trajectory]) -> None:
        self.trajectories.extend(trajectories)

    def _flatten_trajectory(self, trajectory: Trajectory) -> dict:
        from rlinf.data.storage.replay.buffer import TrajectoryReplayBuffer

        return TrajectoryReplayBuffer._flatten_trajectory(self, trajectory)


def _make_prefix_obs(
    val: float,
    *,
    z_dim: int = 4,
    proprio_dim: int = 3,
    ref_len: int = 20,
    action_dim: int = 2,
) -> dict[str, torch.Tensor]:
    return {
        "z_rl": torch.full((z_dim,), val, dtype=torch.float32),
        "proprio": torch.full((proprio_dim,), val + 0.1, dtype=torch.float32),
        "ref_chunk": torch.full(
            (ref_len * action_dim,), val + 0.2, dtype=torch.float32
        ),
    }


# ---------------------------------------------------------------------------
# 1. Unified Route & Warmup Gating (Sim & Real)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("env_type", ["real", "maniskill_rlt"])
def test_unified_prefix_route_real_and_sim_warmup_and_online(env_type: str):
    cfg = OmegaConf.create(
        {
            "runner": {},
            "algorithm": {
                "record_only_critical_phase": True,
                "rlt_schedule": {
                    "enable": True,
                    "warmup_post_collect_updates": 500,
                },
            },
            "env": {"train": {"env_type": env_type}},
        }
    )
    route = build_rlt_route(cfg)
    assert isinstance(route, UnifiedRLTRoute)

    batch_size, chunk_len, action_dim = 2, 4, 3
    student_actions = torch.full((batch_size, chunk_len, action_dim), 2.0)
    ref_chunk = torch.full((batch_size, chunk_len * 2, action_dim), -1.0)
    rlt_obs = {
        "z_rl": torch.zeros(batch_size, 8),
        "proprio": torch.zeros(batch_size, 5),
        "ref_chunk": ref_chunk.reshape(batch_size, -1),
    }
    # Env 0 is non-critical, env 1 is critical.
    switch_flags = torch.tensor([[False], [True]])

    # Phase A: During warmup (version < 500), both envs execute base VLA ref_chunk,
    # actor_switch is False, and ONLY critical-phase env 1 is marked record_transition=True.
    warmup_out = route.route(
        RLTRouteContext(
            env_obs={},
            rlt_obs=rlt_obs,
            student_actions=student_actions,
            result={"forward_inputs": {"ref_chunk": rlt_obs["ref_chunk"].clone()}},
            mode="train",
            rlt_switch_flags=switch_flags,
            version=100,
        )
    )
    assert not route.actor_routing_enabled(100)
    assert torch.allclose(warmup_out.actions, torch.full_like(student_actions, -1.0))
    fi_warmup = warmup_out.result["forward_inputs"]
    assert torch.equal(fi_warmup["actor_switch"], torch.tensor([[False], [False]]))
    assert torch.equal(fi_warmup["record_transition"], torch.tensor([[False], [True]]))

    # Phase B: Online (version >= 500), env 0 stays on VLA ref_chunk, env 1 switches to actor.
    online_out = route.route(
        RLTRouteContext(
            env_obs={},
            rlt_obs=rlt_obs,
            student_actions=student_actions,
            result={"forward_inputs": {"ref_chunk": rlt_obs["ref_chunk"].clone()}},
            mode="train",
            rlt_switch_flags=switch_flags,
            version=500,
        )
    )
    assert route.actor_routing_enabled(500)
    assert torch.allclose(
        online_out.actions[0], torch.full((chunk_len, action_dim), -1.0)
    )
    assert torch.allclose(
        online_out.actions[1], torch.full((chunk_len, action_dim), 2.0)
    )
    fi_online = online_out.result["forward_inputs"]
    assert torch.equal(fi_online["actor_switch"], torch.tensor([[False], [True]]))
    assert torch.equal(fi_online["record_transition"], torch.tensor([[False], [True]]))


def test_unified_prefix_route_records_all_when_record_only_critical_phase_false():
    cfg = OmegaConf.create(
        {
            "runner": {},
            "algorithm": {"record_only_critical_phase": False},
            "env": {"train": {"env_type": "real"}},
        }
    )
    route = build_rlt_route(cfg)
    student_actions = torch.ones((2, 4, 3))
    rlt_obs = {
        "z_rl": torch.zeros(2, 4),
        "proprio": torch.zeros(2, 3),
        "ref_chunk": torch.zeros(2, 12),
    }
    out = route.route(
        RLTRouteContext(
            env_obs={},
            rlt_obs=rlt_obs,
            student_actions=student_actions,
            result={"forward_inputs": {"ref_chunk": rlt_obs["ref_chunk"].clone()}},
            mode="train",
            rlt_switch_flags=torch.tensor([[False], [True]]),
            version=0,
        )
    )
    assert torch.equal(
        out.result["forward_inputs"]["record_transition"],
        torch.tensor([[True], [True]]),
    )


# ---------------------------------------------------------------------------
# 2. Transition Replay Config, Multi-Epoch Done Alignment & Bootstrap Mask
# ---------------------------------------------------------------------------


def test_transition_replay_and_config_resolvers():
    real_cfg = OmegaConf.create(
        {
            "algorithm": {"record_only_critical_phase": True},
            "env": {
                "train": {
                    "env_type": "real",
                    "keyboard_reward_wrapper": "rlt_policy_switch_reward",
                }
            },
        }
    )
    assert use_per_step_transition_replay(real_cfg) is True
    assert resolve_bootstrap_mask_source(real_cfg) == "dones"
    assert resolve_chunk_subsample_stride(real_cfg, chunk_len=10) is None

    non_per_step_cfg = OmegaConf.create(
        {
            "algorithm": {"record_only_critical_phase": False},
            "env": {"train": {"env_type": "real"}},
        }
    )
    assert use_per_step_transition_replay(non_per_step_cfg) is False
    assert resolve_bootstrap_mask_source(non_per_step_cfg) == "terminations"

    maniskill_cfg = OmegaConf.create(
        {
            "algorithm": {"chunk_subsample_stride": 2},
            "env": {"train": {"env_type": "maniskill_rlt"}},
        }
    )
    assert use_per_step_transition_replay(maniskill_cfg) is True
    assert resolve_bootstrap_mask_source(maniskill_cfg) == "dones"
    assert resolve_chunk_subsample_stride(maniskill_cfg, chunk_len=10) == 2

    explicit_cfg = OmegaConf.create(
        {
            "algorithm": {"bootstrap_mask_source": "terminations"},
            "env": {"train": {"env_type": "maniskill_rlt"}},
        }
    )
    assert resolve_bootstrap_mask_source(explicit_cfg) == "terminations"


def test_replay_service_filters_critical_phase_for_realworld_and_aligns_multi_epoch_dones():
    """Verify real-world critical-phase filtering, rollout_epoch>1 done alignment,
    and preservation of real next_obs on truncated steps."""
    cfg = OmegaConf.create(
        {
            "algorithm": {
                "record_only_critical_phase": True,
                "chunk_subsample_stride": 1,
            },
            "env": {
                "train": {
                    "env_type": "real",
                    "auto_reset": True,
                    "keyboard_reward_wrapper": "rlt_policy_switch",
                }
            },
        }
    )
    service = RLTReplayService(cfg)
    buf = _MemoryReplayBuffer()
    service.bind_buffers(buf, None)

    # 2 rollout epochs x 2 chunks/epoch = 4 steps total, 1 env, chunk_len = 2, action_dim = 2.
    # Trajectory.dones has shape [T + rollout_epoch, B, C] = [6, 1, 2]
    # with an initial False slot at index 0 (epoch 0) and index 3 (epoch 1).
    T, B, C, A = 4, 1, 2, 2
    dones = torch.zeros((6, B, C), dtype=torch.bool)
    terminations = torch.zeros((6, B, C), dtype=torch.bool)
    truncations = torch.zeros((6, B, C), dtype=torch.bool)

    # Epoch 0, step 1 (dones index 2): pure truncation!
    dones[2, 0, -1] = True
    truncations[2, 0, -1] = True
    # Epoch 1, step 3 (dones index 5): real termination!
    dones[5, 0, -1] = True
    terminations[5, 0, -1] = True

    curr_z = torch.arange(T, dtype=torch.float32).reshape(T, B, 1).expand(T, B, 4)
    next_z = (
        (torch.arange(T, dtype=torch.float32) + 100.0).reshape(T, B, 1).expand(T, B, 4)
    )
    # Record steps 1 (truncated) and 3 (terminated); skip non-critical steps 0 and 2.
    record_flags = torch.tensor([[[False]], [[True]], [[False]], [[True]]])

    trajectory = Trajectory(
        max_episode_length=2,
        actions=torch.arange(T * B * C * A, dtype=torch.float32).reshape(T, B, C * A),
        rewards=torch.tensor([[[0.0, 0.0]], [[0.0, 0.5]], [[0.0, 0.0]], [[0.0, 1.0]]]),
        dones=dones,
        terminations=terminations,
        truncations=truncations,
        forward_inputs={"record_transition": record_flags},
        curr_obs={
            "z_rl": curr_z,
            "proprio": torch.zeros(T, B, 3),
            "ref_chunk": torch.zeros(T, B, C * A),
        },
        next_obs={
            "z_rl": next_z,
            "proprio": torch.ones(T, B, 3),
            "ref_chunk": torch.ones(T, B, C * A),
        },
    )

    result = service.ingest([trajectory])
    assert result.transitions == 2
    assert result.completed_episodes == 2
    assert len(buf.trajectories) == 2

    # First stored transition: step 1 (truncated, NOT terminated) with real next_obs preserved.
    t0 = buf.trajectories[0]
    assert bool(t0.dones.any()) is True
    assert bool(t0.truncations.any()) is True
    assert bool(t0.terminations.any()) is False
    assert torch.allclose(t0.curr_obs["z_rl"], torch.full((1, 1, 4), 1.0))
    assert torch.allclose(t0.next_obs["z_rl"], torch.full((1, 1, 4), 101.0))

    # Second stored transition: step 3 (terminated in epoch 1) — verifies rollout_epoch>1 alignment!
    t1 = buf.trajectories[1]
    assert bool(t1.dones.any()) is True
    assert bool(t1.terminations.any()) is True
    assert bool(t1.truncations.any()) is False
    assert torch.allclose(t1.curr_obs["z_rl"], torch.full((1, 1, 4), 3.0))
    assert torch.allclose(t1.next_obs["z_rl"], torch.full((1, 1, 4), 103.0))


@pytest.mark.parametrize("mask_source", ["terminations", "dones"])
def test_bootstrap_mask_source_terminations_vs_dones(mask_source: str):
    from rlinf.models.embodiment.base_policy import ForwardType

    cfg = OmegaConf.create(
        {
            "algorithm": {
                "loss_type": "rlt_ac",
                "bootstrap_type": "standard",
                "bootstrap_mask_source": mask_source,
                "gamma": 0.9,
                "agg_q": "min",
                "actor_agg_q": "q1",
                "q_weight": 1.0,
                "bc_weight": 1.0,
                "reference_dropout_prob": 0.5,
                "backup_entropy": False,
                "entropy_tuning": {"alpha_type": "fixed_alpha"},
            },
            "actor": {
                "model": {
                    "num_action_chunks": 2,
                    "action_dim": 2,
                    "actor_head": {"name": "fixed_std_mlp"},
                    "critic_head": {"name": "multi_q_mlp", "num_q_heads": 2},
                }
            },
            "env": {"train": {"env_type": "real"}},
        }
    )
    algo = RLTACAlgorithm(cfg)

    class _ConstantModel:
        def __call__(self, *, forward_type, obs, actions=None, **kwargs):
            bsz = obs["z_rl"].shape[0]
            if forward_type == ForwardType.SAC:
                return torch.zeros((bsz, 4)), torch.zeros((bsz, 4)), None
            # Return Q = 0.0 on online model so MSE loss directly reflects target_q^2.
            return torch.zeros((bsz, 2))

    class _ConstantTargetModel:
        def __call__(self, *, forward_type, obs, actions=None, **kwargs):
            bsz = obs["z_rl"].shape[0]
            if forward_type == ForwardType.SAC:
                return torch.zeros((bsz, 4)), torch.zeros((bsz, 4)), None
            return torch.full((bsz, 2), 10.0)

    context = SimpleNamespace(
        model=_ConstantModel(),
        target_model=_ConstantTargetModel(),
        torch_dtype=torch.float32,
        cfg=cfg,
    )

    # Batch item 0: pure truncation (terminated=False, done=True).
    # Batch item 1: real termination (terminated=True, done=True).
    batch = {
        "curr_obs": {
            "z_rl": torch.zeros((2, 4)),
            "proprio": torch.zeros((2, 3)),
            "ref_chunk": torch.zeros((2, 4)),
        },
        "next_obs": {
            "z_rl": torch.zeros((2, 4)),
            "proprio": torch.zeros((2, 3)),
            "ref_chunk": torch.zeros((2, 4)),
        },
        "actions": torch.zeros((2, 4)),
        "rewards": torch.zeros((2, 2)),
        "terminations": torch.tensor([[False, False], [False, True]]),
        "dones": torch.tensor([[False, True], [False, True]]),
    }
    loss, _ = algo.critic_loss(context, batch)
    # With Q_online=0, reward=0, Q_next=10, gamma=0.9, horizon=2:
    # - mask_source="terminations": item 0 target = 8.1, item 1 target = 0 -> mean MSE = (8.1^2 + 0) / 2
    # - mask_source="dones": both items masked -> loss = 0.0
    expected_loss = (
        ((0.9**2 * 10.0) ** 2) / 2.0 if mask_source == "terminations" else 0.0
    )
    assert loss.item() == pytest.approx(expected_loss, abs=1e-4)


# ---------------------------------------------------------------------------
# 3. Configurable Action Bounds (heads.py & td3.py)
# ---------------------------------------------------------------------------


def test_fixed_std_actor_action_bound_none_tanh_clamp():
    torch.manual_seed(0)
    state = torch.zeros((3, 6))
    ref = torch.zeros((3, 8))

    def _make_head(action_bound: str, **extra) -> FixedStdMLPActor:
        head = FixedStdMLPActor(
            state_dim=6,
            reference_dim=8,
            action_dim=4,
            cfg={
                "hidden_dims": [8],
                "fixed_std": 0.001,
                "action_bound": action_bound,
                **extra,
            },
        )
        # Force final linear bias to [3.0, -3.0, 0.5, 5.0] with zero weights.
        with torch.no_grad():
            head.actor_mean.weight.zero_()
            head.actor_mean.bias.copy_(torch.tensor([3.0, -3.0, 0.5, 5.0]))
        return head

    unbounded = _make_head("none")
    mean_none = unbounded.mean_action(state, ref)
    fwd_none, _ = unbounded(
        state,
        ref,
        deterministic=True,
        apply_reference_dropout=False,
        reference_dropout_prob=0.0,
        apply_action_noise=False,
    )
    assert torch.allclose(mean_none[0], torch.tensor([3.0, -3.0, 0.5, 5.0]))
    assert torch.allclose(fwd_none, mean_none)

    tanh_head = _make_head("tanh")
    mean_tanh = tanh_head.mean_action(state, ref)
    assert (mean_tanh.abs() < 1.0).all()
    assert torch.allclose(mean_tanh[0], torch.tanh(torch.tensor([3.0, -3.0, 0.5, 5.0])))

    clamp_head = _make_head(
        "clamp",
        action_low=[-2.0, -1.5, 0.0, -4.0],
        action_high=[2.0, 1.5, 1.0, 4.0],
    )
    mean_clamp = clamp_head.mean_action(state, ref)
    assert torch.allclose(mean_clamp[0], torch.tensor([2.0, -1.5, 0.5, 4.0]))


def test_prefix_actor_heads_default_to_unbounded_action_bound():
    """Omitting action_bound must not silently squash physical actions to [-1, 1]."""
    state = torch.zeros((2, 6))
    ref = torch.zeros((2, 8))
    target = torch.tensor([3.0, -3.0, 0.5, 5.0])

    fixed_head = FixedStdMLPActor(
        state_dim=6,
        reference_dim=8,
        action_dim=4,
        cfg={"hidden_dims": [8], "fixed_std": 0.001},
    )
    assert fixed_head.action_bound.mode == "none"
    with torch.no_grad():
        fixed_head.actor_mean.weight.zero_()
        fixed_head.actor_mean.bias.copy_(target)
    fixed_out, _ = fixed_head(
        state,
        ref,
        deterministic=True,
        apply_reference_dropout=False,
        reference_dropout_prob=0.0,
        apply_action_noise=False,
    )
    assert torch.allclose(fixed_out[0], target)

    det_head = DeterministicMLPActor(
        state_dim=6,
        reference_dim=8,
        action_dim=4,
        cfg={"hidden_dims": [8], "noise_sigma": 0.1},
    )
    assert det_head.action_bound.mode == "none"
    with torch.no_grad():
        det_head.mlp[-1].weight.zero_()
        det_head.mlp[-1].bias.copy_(target)
    det_out, _ = det_head(
        state,
        ref,
        deterministic=True,
        apply_reference_dropout=False,
        reference_dropout_prob=0.0,
        apply_action_noise=False,
    )
    assert torch.allclose(det_out[0], target)


def test_td3_target_actions_respect_configured_action_bound():
    torch.manual_seed(0)

    def _build_policy(action_bound: str, **extra) -> FlexRLTMLPPolicy:
        actor_head_cfg = {
            "name": "deterministic_mlp",
            "hidden_dims": [8],
            "action_bound": action_bound,
            **extra,
        }
        policy = FlexRLTMLPPolicy(
            prefix_dim=4,
            proprio_dim=2,
            action_dim=2,
            num_action_chunks=2,
            ref_num_action_chunks=2,
            actor_head_cfg=actor_head_cfg,
            critic_head_cfg={"name": "multi_q_mlp", "hidden_dims": [8]},
        )
        assert isinstance(policy.actor_head, DeterministicMLPActor)
        with torch.no_grad():
            last_linear = policy.actor_head.mlp[-1]
            last_linear.weight.zero_()
            last_linear.bias.copy_(torch.tensor([4.0, -4.0, 2.5, -2.5]))
        return policy

    cfg = OmegaConf.create(
        {
            "algorithm": {
                "loss_type": "rlt_td3",
                "target_policy_noise": 0.1,
                "target_noise_clip": 0.2,
                "q_weight": 1.0,
                "bc_weight": 1.0,
                "reference_dropout_prob": 0.5,
                "entropy_tuning": {"alpha_type": "fixed_alpha"},
            },
            "actor": {
                "model": {
                    "num_action_chunks": 2,
                    "action_dim": 2,
                    "actor_head": {"name": "deterministic_mlp"},
                    "critic_head": {"name": "multi_q_mlp", "num_q_heads": 2},
                }
            },
        }
    )
    algo = RLTTD3Algorithm(cfg)
    obs = {
        "z_rl": torch.zeros((2, 4)),
        "proprio": torch.zeros((2, 2)),
        "ref_chunk": torch.zeros((2, 4)),
    }

    # Unbounded TD3 target actions stay around +/-4.0 (NOT clipped to [-1, 1]).
    unbounded_policy = _build_policy("none")
    act_none = algo.target_actions(SimpleNamespace(target_model=unbounded_policy), obs)
    assert (act_none[:, 0] > 3.5).all()
    assert (act_none[:, 1] < -3.5).all()

    # Custom bounded TD3 target actions respect [-3.0, 3.0].
    bounded_policy = _build_policy("clamp", action_low=-3.0, action_high=3.0)
    act_clamp = algo.target_actions(SimpleNamespace(target_model=bounded_policy), obs)
    assert (act_clamp <= 3.0).all() and (act_clamp >= -3.0).all()
    assert (act_clamp[:, 0] > 2.5).all()


# ---------------------------------------------------------------------------
# 4. Unified Proprio Normalization (rlt_config.py & prefix.py)
# ---------------------------------------------------------------------------


def test_openpi_prefix_proprio_source_normalized_and_raw(monkeypatch):
    from rlinf.models.embodiment.openpi import prefix as prefix_mod
    from rlinf.models.embodiment.openpi.prefix import OpenPiPrefixMixin
    from rlinf.models.embodiment.openpi.rlt_config import (
        OpenPiPytorchRLTConfig,
        build_rlt_config,
    )

    monkeypatch.setattr(
        prefix_mod, "preprocess_observation", lambda obs, train=False: obs
    )

    # Verify build_rlt_config defaults to normalized and validates invalid values.
    default_rlt_cfg = build_rlt_config(
        OmegaConf.create({"use_rlt": True}),
        parent_cfg=OmegaConf.create({"prefix": {"pool": "rlt_token"}}),
    )
    assert default_rlt_cfg.proprio_source == "normalized"
    raw_rlt_cfg = build_rlt_config(
        OmegaConf.create({"use_rlt": True}),
        parent_cfg=OmegaConf.create(
            {"prefix": {"pool": "rlt_token", "proprio_source": "raw"}}
        ),
    )
    assert raw_rlt_cfg.proprio_source == "raw"
    with pytest.raises(ValueError, match="proprio_source"):
        build_rlt_config(
            OmegaConf.create({"use_rlt": True}),
            parent_cfg=OmegaConf.create(
                {"prefix": {"pool": "rlt_token", "proprio_source": "invalid"}}
            ),
        )

    class _DummyOpenPi(OpenPiPrefixMixin):
        def __init__(self, config_name: str, proprio_source: str) -> None:
            self.config_name = config_name
            self.rlt_cfg = OpenPiPytorchRLTConfig(
                use_rlt=True,
                prefix_pool="rlt_token",
                proprio_source=proprio_source,
            )

        def _require_rlt(self) -> None:
            return None

        def env_obs_to_observation(self, env_obs):
            return SimpleNamespace(
                state=torch.tensor([[0.1, 0.2, 0.3, 0.0, 0.0]], dtype=torch.float32),
                tokenized_prompt=None,
            )

        def build_prefix_cache(self, prepared_observation):
            return (
                torch.zeros((1, 4, 8), dtype=torch.float32),
                torch.ones((1, 4), dtype=torch.bool),
                None,
            )

        def _select_rlt_prefix_embeddings(
            self, prefix_output, prefix_mask, lang_tokens
        ):
            return prefix_output, prefix_mask

        def _encode_rlt_flat(self, selected_prefix, selected_mask):
            return torch.ones((1, 8), dtype=torch.float32)

        def _sample_actions_from_prefix_cache(
            self, prepared_observation, prefix_mask, kv_cache
        ):
            return torch.zeros((1, 4, 7), dtype=torch.float32)

        def output_transform(self, out):
            return out

        def _select_configured_state(self, states):
            return states

    raw_env_obs = {
        "states": torch.tensor([[10.0, 20.0, 30.0]], dtype=torch.float32),
        "task_descriptions": ["insert"],
    }

    # Default normalized source works for real-world config names too (no ManiSkill hack!).
    norm_model = _DummyOpenPi("pi05_franka_state", "normalized")
    norm_out = norm_model.extract_prefix_obs(raw_env_obs)
    assert torch.allclose(norm_out["proprio"], torch.tensor([[0.1, 0.2, 0.3]]))

    # Explicit raw source returns unnormalized states.
    raw_model = _DummyOpenPi("pi05_franka_state", "raw")
    raw_out = raw_model.extract_prefix_obs(raw_env_obs)
    assert torch.allclose(raw_out["proprio"], torch.tensor([[10.0, 20.0, 30.0]]))


# ---------------------------------------------------------------------------
# 5. Real-World Environment Fixes & Combined Keyboard Wrapper
# ---------------------------------------------------------------------------


def test_realworld_env_chunk_step_stops_after_mid_chunk_termination():
    from rlinf.envs.real.env import RealWorldEnv

    env = object.__new__(RealWorldEnv)
    env.num_envs = 1
    env.auto_reset = False
    env.ignore_terminations = False
    env.env = SimpleNamespace(envs=[])

    step_calls = 0

    def _fake_step(actions, auto_reset=False):
        nonlocal step_calls
        step_calls += 1
        terminated = step_calls == 3
        reward = 1.0 if terminated else 0.0
        obs = {"states": torch.full((1, 2), float(step_calls))}
        infos = {"rlt_switch_flags": torch.tensor([True])}
        return (
            obs,
            torch.tensor([reward]),
            torch.tensor([terminated]),
            torch.tensor([False]),
            infos,
        )

    env.step = _fake_step

    chunk_actions = np.zeros((1, 6, 2), dtype=np.float32)
    obs_list, chunk_rewards, chunk_terms, chunk_truncs, infos_list = env.chunk_step(
        chunk_actions
    )
    # Physical robot must NOT be stepped after step 3 terminates!
    assert step_calls == 3
    assert len(obs_list) == 6
    assert len(infos_list) == 6
    assert torch.equal(chunk_rewards, torch.tensor([[0.0, 0.0, 1.0, 0.0, 0.0, 0.0]]))
    assert torch.equal(
        chunk_terms, torch.tensor([[False, False, True, False, False, False]])
    )
    assert not bool(chunk_truncs.any())


def test_keyboard_rlt_policy_switch_reward_wrapper_and_composable_stack(monkeypatch):
    import gymnasium as gym
    from gymnasium import spaces

    from rlinf.envs.real.wrappers import WrapperStack
    from rlinf.envs.real.wrappers.episode import (
        KeyboardRLTPolicySwitchRewardWrapper,
        KeyboardRLTPolicySwitchWrapper,
    )
    from rlinf.envs.real.wrappers.episode import session as session_mod

    class _FakeKeyboardListener:
        def __init__(self, device=None) -> None:
            self.device = device

        def pop_pressed_keys(self):
            return []

        def poll(self):
            return []

        def clear(self) -> None:
            pass

        def close(self) -> None:
            pass

    monkeypatch.setattr(session_mod, "KeyboardListener", _FakeKeyboardListener)

    class _DummyGymEnv(gym.Env):
        def __init__(self) -> None:
            self.observation_space = spaces.Box(-1.0, 1.0, shape=(2,))
            self.action_space = spaces.Box(-1.0, 1.0, shape=(2,))
            self.config = SimpleNamespace(is_dummy=False)

        def reset(self, *, seed=None, options=None):
            return np.zeros(2, dtype=np.float32), {}

        def step(self, action):
            return np.zeros(2, dtype=np.float32), 0.25, False, False, {}

    queued_keys: list[list[str]] = []

    def _fake_presses(self):
        return queued_keys.pop(0) if queued_keys else []

    monkeypatch.setattr(KeyboardRLTPolicySwitchRewardWrapper, "presses", _fake_presses)
    monkeypatch.setattr(
        KeyboardRLTPolicySwitchRewardWrapper, "log", lambda self, *a, **kw: None
    )

    wrapper = KeyboardRLTPolicySwitchRewardWrapper(_DummyGymEnv(), device="dummy")
    wrapper.reset()

    # Step 1: no key -> non-critical, reward overridden to 0.0, not terminated.
    queued_keys.append([])
    _, r, term, trunc, info = wrapper.step(np.zeros(2))
    assert r == 0.0 and not term and not trunc
    assert info["rlt_switch_flags"] is False

    # Step 2: press 'b' -> enter critical phase, reward 0.0, not terminated.
    queued_keys.append(["b"])
    _, r, term, trunc, info = wrapper.step(np.zeros(2))
    assert r == 0.0 and not term and not trunc
    assert info["rlt_switch_flags"] is True
    assert info["rlt_policy_switch_event"] == "enter_actor"

    # Step 3: press 'c' -> sparse +1.0 success & terminate.
    queued_keys.append(["c"])
    _, r, term, trunc, info = wrapper.step(np.zeros(2))
    assert r == 1.0 and term is True and not trunc
    assert info["rlt_switch_flags"] is True
    assert info["rlt_policy_switch_event"] == "success"

    # Reset clears critical phase; pressing 'a' gives 0.0 failure & terminates.
    wrapper.reset()
    queued_keys.append(["a"])
    _, r, term, trunc, info = wrapper.step(np.zeros(2))
    assert r == 0.0 and term is True and not trunc
    assert info["rlt_switch_flags"] is False
    assert info["rlt_policy_switch_event"] == "failure"

    # Composable list mode on WrapperStack.
    monkeypatch.setattr(KeyboardRLTPolicySwitchWrapper, "presses", lambda self: [])
    cfg = {
        "keyboard_reward_wrapper": ["rlt_policy_switch"],
        "keyboard_device": "dummy",
    }
    stack = WrapperStack(_DummyGymEnv(), cfg)
    stack._apply_keyboard_reward()
    assert isinstance(stack.env, KeyboardRLTPolicySwitchWrapper)


# ---------------------------------------------------------------------------
# 6. Async Worker Fixes
# ---------------------------------------------------------------------------


def test_async_sac_worker_respects_train_actor_steps(monkeypatch):
    import torch.distributed as dist

    from rlinf.scheduler import Worker
    from rlinf.workers.actor.async_fsdp_sac_policy_worker import (
        AsyncEmbodiedSACFSDPPolicy,
    )

    monkeypatch.setattr(dist, "barrier", lambda: None)
    monkeypatch.setattr(
        Worker,
        "torch_platform",
        SimpleNamespace(synchronize=lambda: None, empty_cache=lambda: None),
    )

    worker = object.__new__(AsyncEmbodiedSACFSDPPolicy)
    worker.cfg = OmegaConf.create(
        {
            "algorithm": {
                "update_epoch": 1,
                "train_actor_steps": 500,
                "replay_buffer": {"min_buffer_size": 100},
            },
            "actor": {
                "global_batch_size": 4,
                "micro_batch_size": 4,
                "enable_offload": False,
            },
        }
    )
    worker._world_size = 1
    worker.update_step = 0
    worker.model = SimpleNamespace(train=lambda: None)
    buffer_size = [200]

    async def _is_ready_async(threshold):
        return buffer_size[0] >= threshold

    worker.replay_buffer = SimpleNamespace(
        is_ready=lambda threshold: buffer_size[0] >= threshold,
        is_ready_async=_is_ready_async,
    )
    seen_train_actor: list[bool] = []
    worker.update_one_epoch = lambda train_actor: (
        seen_train_actor.append(train_actor) or {"loss": 1.0}
    )
    worker.process_train_metrics = lambda m: m
    worker._drain_received_trajectories = lambda **kw: None

    import inspect

    raw_run_training = inspect.unwrap(AsyncEmbodiedSACFSDPPolicy.run_training)

    # Buffer size 200 >= min_buffer_size(100), but < train_actor_steps(500) -> train_actor=False.
    asyncio.run(raw_run_training(worker))
    assert seen_train_actor == [False]

    # Once buffer reaches 500 -> train_actor=True.
    buffer_size[0] = 500
    asyncio.run(raw_run_training(worker))
    assert seen_train_actor == [False, True]


def test_async_prefix_worker_returns_empty_metrics_when_idle():
    from rlinf.workers.actor.fsdp_rlt_policy_worker import (
        AsyncRLTFSDPPolicy,
    )

    worker = object.__new__(AsyncRLTFSDPPolicy)
    worker.cfg = OmegaConf.create({"actor": {"enable_offload": False}})
    worker.update_schedule = SimpleNamespace(enabled=True)
    worker._recv_queue = None
    worker._plan_updates = lambda: SimpleNamespace(updates=0)
    synced = []
    worker._synchronize_after_training = lambda: synced.append(True)

    result = asyncio.run(worker.run_training())
    assert result == {}
    assert synced == [True]


# ---------------------------------------------------------------------------
# 7. Stride-2 Overlapping Action Chunk Subsampling (Phase 2)
# ---------------------------------------------------------------------------


def test_substep_obs_indices_validation_and_values():
    assert substep_obs_indices(10, 2) == (1, 3, 5, 7)
    assert substep_obs_indices(10, 5) == (4,)
    with pytest.raises(ValueError):
        substep_obs_indices(10, 3)
    with pytest.raises(ValueError):
        substep_obs_indices(10, 10)
    with pytest.raises(ValueError):
        substep_obs_indices(10, 0)


def test_expand_env_subsampled_transitions_overlapping_windows():
    C, S, A = 10, 2, 2
    num_chunks = 2

    # Encode exact step index into z_rl so we can assert exact obs alignment.
    curr_obs_seq = [_make_prefix_obs(float(t * C)) for t in range(num_chunks)]
    next_obs_seq = [_make_prefix_obs(float((t + 1) * C)) for t in range(num_chunks)]
    substep_obs_seq = []
    for t in range(num_chunks):
        subs = [_make_prefix_obs(float(t * C + off)) for off in range(S, C, S)]
        substep_obs_seq.append(
            {k: torch.stack([s[k] for s in subs], dim=0) for k in subs[0]}
        )

    # Action at step s is [s, s + 0.5]; reward at step s is float(s).
    step_ids = torch.arange(num_chunks * C, dtype=torch.float32)
    actions_seq = torch.stack([step_ids, step_ids + 0.5], dim=-1).reshape(
        num_chunks, C, A
    )
    rewards_seq = step_ids.reshape(num_chunks, C)
    zeros_b = torch.zeros((num_chunks, C), dtype=torch.bool)

    transitions, completed = expand_env_subsampled_transitions(
        curr_obs_seq=curr_obs_seq,
        next_obs_seq=next_obs_seq,
        substep_obs_seq=substep_obs_seq,
        actions_seq=actions_seq,
        rewards_seq=rewards_seq,
        terminations_seq=zeros_b,
        truncations_seq=zeros_b,
        dones_seq=zeros_b,
        intervene_flags_seq=None,
        record_flags=[True, True],
        stride=S,
        chunk_len=C,
        auto_reset=True,
    )
    assert completed == 0
    # Valid start steps in [0..19] with window length 10 and stride 2: 0, 2, 4, 6, 8, 10 -> 6 windows.
    assert len(transitions) == 6
    for idx, start_step in enumerate(range(0, 12, 2)):
        tr = transitions[idx]
        assert tr.curr_obs["z_rl"][0, 0, 0].item() == pytest.approx(float(start_step))
        assert tr.next_obs["z_rl"][0, 0, 0].item() == pytest.approx(
            float(start_step + C)
        )
        expected_rewards = torch.arange(start_step, start_step + C, dtype=torch.float32)
        assert torch.allclose(tr.rewards.reshape(-1), expected_rewards)
        expected_actions = torch.stack(
            [expected_rewards, expected_rewards + 0.5], dim=-1
        ).reshape(-1)
        assert torch.allclose(tr.actions.reshape(-1), expected_actions)


def test_expand_env_subsampled_transitions_mid_chunk_termination_and_interventions():
    C, S, A = 10, 2, 2
    # Chunk 0 terminates at step 4 (active_steps = 5) with reward 1.0 and intervention at step 2;
    # Chunk 1 is a brand-new episode (auto_reset=True) that is NOT critical (record_flags[1]=False).
    curr_obs_seq = [_make_prefix_obs(0.0), _make_prefix_obs(100.0)]
    next_obs_seq = [_make_prefix_obs(10.0), _make_prefix_obs(110.0)]
    substep_obs_seq = [
        {
            k: torch.stack(
                [_make_prefix_obs(float(base + off))[k] for off in range(S, C, S)],
                dim=0,
            )
            for k in ("z_rl", "proprio", "ref_chunk")
        }
        for base in (0, 100)
    ]

    actions_seq = torch.zeros((2, C, A))
    actions_seq[0, 2] = torch.tensor([9.0, 8.0])  # human intervention at step 2
    actions_seq[1] = (
        77.0  # next-episode actions must NEVER leak into episode 0 windows!
    )

    rewards_seq = torch.zeros((2, C))
    rewards_seq[0, 4] = 1.0
    rewards_seq[1, 0] = 5.0

    terms_seq = torch.zeros((2, C), dtype=torch.bool)
    terms_seq[0, 4] = True
    truncs_seq = torch.zeros((2, C), dtype=torch.bool)
    dones_seq = terms_seq.clone()
    intv_seq = torch.zeros((2, C), dtype=torch.bool)
    intv_seq[0, 2] = True

    transitions, completed = expand_env_subsampled_transitions(
        curr_obs_seq=curr_obs_seq,
        next_obs_seq=next_obs_seq,
        substep_obs_seq=substep_obs_seq,
        actions_seq=actions_seq,
        rewards_seq=rewards_seq,
        terminations_seq=terms_seq,
        truncations_seq=truncs_seq,
        dones_seq=dones_seq,
        intervene_flags_seq=intv_seq,
        record_flags=[True, False],
        stride=S,
        chunk_len=C,
        auto_reset=True,
    )
    assert completed == 1
    # Episode 0 active steps = 5 -> start steps 0, 2, 4 -> 3 transitions.
    # Episode 1 has record_flags[1]=False -> 0 transitions.
    assert len(transitions) == 3

    # Start step 0: reward 1.0 at index 4, terminated at index 4, zero-padded afterwards.
    assert transitions[0].rewards.reshape(-1)[4].item() == 1.0
    assert transitions[0].rewards.reshape(-1)[5:].sum().item() == 0.0
    assert bool(transitions[0].terminations.reshape(-1)[4].item()) is True
    assert not (transitions[0].actions == 77.0).any()
    # Intervention at step 2 overwrote ref_chunk slot 2 with [9.0, 8.0].
    ref_0 = transitions[0].curr_obs["ref_chunk"].reshape(-1, A)
    assert torch.allclose(ref_0[2], torch.tensor([9.0, 8.0]))

    # Start step 2: intervention is now at slot 0; terminal reward is at slot 2.
    assert transitions[1].rewards.reshape(-1)[2].item() == 1.0
    ref_1 = transitions[1].curr_obs["ref_chunk"].reshape(-1, A)
    assert torch.allclose(ref_1[0], torch.tensor([9.0, 8.0]))

    # Start step 4: terminal reward is at slot 0; next_obs is terminal_next_obs (10.0).
    assert transitions[2].rewards.reshape(-1)[0].item() == 1.0
    assert transitions[2].next_obs["z_rl"][0, 0, 0].item() == pytest.approx(10.0)


def test_env_part_intermediate_obs_split_merge_complete():
    key_a = TrajectoryKey(0, 0, 0, 0, 0)
    part = EnvPart(
        sources=[
            TrajectorySource(key_a, 2, offset=0),
            TrajectorySource(key_a, 1, offset=2),
        ],
        transition=EnvTransition(rewards=torch.zeros((3, 4))),
        intermediate_obs=[
            {"states": torch.arange(3, dtype=torch.float32).reshape(3, 1)},
            {"states": torch.arange(10, 13, dtype=torch.float32).reshape(3, 1)},
        ],
    )
    split_parts = part.split()
    assert len(split_parts) == 2
    assert len(split_parts[0].intermediate_obs) == 2
    assert split_parts[0].intermediate_obs[0]["states"].shape == (2, 1)
    assert split_parts[1].intermediate_obs[1]["states"].item() == 12.0

    merged = EnvPart.merge(split_parts)
    assert len(merged.intermediate_obs) == 2
    assert torch.equal(
        merged.intermediate_obs[0]["states"], part.intermediate_obs[0]["states"]
    )

    completed = merged.complete(
        next_obs=None,
        next_rlt_obs=None,
        intermediate_rlt_obs={"z_rl": torch.ones((3, 2, 4))},
    )
    assert completed.intermediate_obs is None
    assert completed.intermediate_rlt_obs["z_rl"].shape == (3, 2, 4)


def test_replay_service_end_to_end_subsampling():
    cfg = OmegaConf.create(
        {
            "algorithm": {
                "record_only_critical_phase": True,
                "chunk_subsample_stride": 2,
            },
            "env": {
                "train": {
                    "env_type": "real",
                    "auto_reset": True,
                }
            },
        }
    )
    service = RLTReplayService(cfg)
    buf = _MemoryReplayBuffer()
    service.bind_buffers(buf, None)

    T, B, C, A = 2, 1, 4, 2  # K = C // S - 1 = 1 substep per chunk
    curr_obs = {
        "z_rl": torch.tensor([[[0.0, 0.0]], [[4.0, 4.0]]]),
        "proprio": torch.zeros((T, B, 3)),
        "ref_chunk": torch.zeros((T, B, C * A)),
    }
    next_obs = {
        "z_rl": torch.tensor([[[4.0, 4.0]], [[8.0, 8.0]]]),
        "proprio": torch.zeros((T, B, 3)),
        "ref_chunk": torch.zeros((T, B, C * A)),
    }
    forward_inputs = {
        "record_transition": torch.ones((T, B, 1), dtype=torch.bool),
        f"{RLT_SUBSTEP_PREFIX}z_rl": torch.tensor([[[[2.0, 2.0]]], [[[6.0, 6.0]]]]),
        f"{RLT_SUBSTEP_PREFIX}proprio": torch.zeros((T, B, 1, 3)),
        f"{RLT_SUBSTEP_PREFIX}ref_chunk": torch.zeros((T, B, 1, C * A)),
    }
    dones = torch.zeros((T + 1, B, C), dtype=torch.bool)
    traj = Trajectory(
        max_episode_length=T,
        actions=torch.arange(T * B * C * A, dtype=torch.float32).reshape(T, B, C * A),
        rewards=torch.ones((T, B, C)),
        dones=dones,
        terminations=dones.clone(),
        truncations=dones.clone(),
        forward_inputs=forward_inputs,
        curr_obs=curr_obs,
        next_obs=next_obs,
    )

    res = service.ingest([traj])
    # 2 chunks of length 4 with stride 2 -> start steps 0, 2, 4 -> 3 overlapping transitions!
    assert res.transitions == 3
    assert [t.curr_obs["z_rl"][0, 0, 0].item() for t in buf.trajectories] == [
        0.0,
        2.0,
        4.0,
    ]
    assert [t.next_obs["z_rl"][0, 0, 0].item() for t in buf.trajectories] == [
        4.0,
        6.0,
        8.0,
    ]
    for tr in buf.trajectories:
        assert not any(k.startswith(RLT_SUBSTEP_PREFIX) for k in tr.forward_inputs)


# ---------------------------------------------------------------------------
# 8. Readable rlt_* and flex_rlt_* loss_type Aliases
# ---------------------------------------------------------------------------


def test_rlt_and_flex_rlt_loss_type_resolution_and_algorithm_build():
    from rlinf.algorithms.rlt import (
        build_rlt_algorithm,
        is_rlt_loss,
        parse_rlt_loss_type,
        resolve_rlt_algorithm_name,
    )

    assert parse_rlt_loss_type("rlt_ac") == (True, "ac")
    assert parse_rlt_loss_type("rlt_td3") == (True, "td3")
    assert parse_rlt_loss_type("flex_rlt_td3") == (True, "td3")
    assert parse_rlt_loss_type("flex_rlt_custom") == (True, "custom")
    assert parse_rlt_loss_type("rlt") == (True, None)
    assert parse_rlt_loss_type("flex_rlt") == (True, None)
    assert parse_rlt_loss_type("prefix_off_policy") == (True, None)
    assert not is_rlt_loss("actor_critic")
    assert not is_rlt_loss("embodied_sac")
    assert not is_rlt_loss("rlt_")
    assert not is_rlt_loss("flex_rlt_")
    assert not is_rlt_loss(None)

    def _base_cfg(loss_type: str, actor_head: str, name: str | None = None):
        algo = {
            "loss_type": loss_type,
            "entropy_tuning": {"alpha_type": "fixed_alpha"},
        }
        if name is not None:
            algo["name"] = name
        return OmegaConf.create(
            {
                "algorithm": algo,
                "actor": {
                    "model": {
                        "num_action_chunks": 4,
                        "action_dim": 2,
                        "actor_head": {"name": actor_head},
                        "critic_head": {"name": "multi_q_mlp", "num_q_heads": 2},
                    }
                },
            }
        )

    ac_algo = build_rlt_algorithm(_base_cfg("rlt_ac", "fixed_std_mlp"))
    assert isinstance(ac_algo, RLTACAlgorithm)
    assert ac_algo.algorithm_name == "ac"

    td3_algo = build_rlt_algorithm(_base_cfg("flex_rlt_td3", "deterministic_mlp"))
    assert isinstance(td3_algo, RLTTD3Algorithm)
    assert td3_algo.algorithm_name == "td3"

    compat_algo = build_rlt_algorithm(
        _base_cfg("prefix_off_policy", "fixed_std_mlp", name="ac")
    )
    assert isinstance(compat_algo, RLTACAlgorithm)

    # Matching explicit name is allowed; conflicting name is rejected clearly.
    assert (
        resolve_rlt_algorithm_name(
            _base_cfg("rlt_td3", "deterministic_mlp", name="td3")
        )
        == "td3"
    )
    with pytest.raises(ValueError, match="conflicts with algorithm.name"):
        resolve_rlt_algorithm_name(_base_cfg("rlt_ac", "fixed_std_mlp", name="td3"))
    with pytest.raises(ValueError, match="algorithm.name is required"):
        resolve_rlt_algorithm_name(_base_cfg("rlt", "fixed_std_mlp"))


def test_unified_route_and_trajectory_step_preserve_realworld_interventions():
    """Real-world env teleop interventions must not be wiped by UnifiedRLTRoute."""
    from rlinf.data.schema.embodied_types import (
        PolicyOutput,
        PolicyPart,
        TrajectoryStep,
    )

    route = UnifiedRLTRoute(
        use_schedule=True,
        warmup_updates=10,
        default_critical_phase=False,
        record_only_critical_phase=True,
    )
    batch, chunk_len, act_dim = 1, 4, 2
    student_actions = torch.ones((batch, chunk_len, act_dim))
    ref_chunk = torch.full((batch, chunk_len * act_dim), 0.5)
    rlt_obs = {
        "z_rl": torch.zeros((batch, 4)),
        "proprio": torch.zeros((batch, 2)),
        "ref_chunk": ref_chunk.clone(),
    }
    routed = route.route(
        RLTRouteContext(
            student_actions=student_actions,
            result={"forward_inputs": dict(rlt_obs)},
            rlt_obs=rlt_obs,
            env_obs={},
            version=20,
            mode="train",
            rlt_switch_flags=torch.ones((batch, chunk_len), dtype=torch.bool),
            intervene_requested=None,
            expert_model=None,
            default_actor_switch=False,
        )
    )
    assert "intervene_flags" not in routed.result

    human_actions = torch.full((batch, chunk_len * act_dim), 2.5)
    human_flags = torch.tensor([[False, True, True, False]], dtype=torch.bool)
    src = [TrajectorySource(TrajectoryKey(0, 0, 0, 0, 0), 1)]
    policy_part = PolicyPart(
        sources=src,
        obs={},
        output=PolicyOutput(
            forward_inputs=routed.result["forward_inputs"],
            intervene_flags=routed.result.get("intervene_flags"),
        ),
    )
    env_part = EnvPart(
        sources=src,
        transition=EnvTransition(
            rewards=torch.zeros((batch, chunk_len)),
            dones=torch.zeros((batch, chunk_len), dtype=torch.bool),
            terminations=torch.zeros((batch, chunk_len), dtype=torch.bool),
            truncations=torch.zeros((batch, chunk_len), dtype=torch.bool),
            intervene_actions=human_actions,
            intervene_flags=human_flags,
        ),
        next_rlt_obs=dict(rlt_obs),
    )
    step = TrajectoryStep.from_parts(
        policy_part,
        env_part,
        rewards=torch.zeros((batch, chunk_len)),
        collect_prev_infos=False,
        include_final_value=False,
        collect_transitions=True,
        enable_rlt=True,
    )
    assert step.intervene_flags is not None
    expected_flags = (
        human_flags.reshape(batch, chunk_len, 1)
        .expand(batch, chunk_len, act_dim)
        .reshape(batch, -1)
    )
    assert torch.equal(step.intervene_flags, expected_flags)
    # Even if an extra all-False policy flag is later merged, env teleop flags survive.
    step.set_intervention_flags(torch.zeros((batch, chunk_len), dtype=torch.bool))
    assert torch.equal(step.intervene_flags, expected_flags)


def test_realworld_env_chunk_step_preserves_mid_chunk_termination_with_auto_reset():
    """With auto_reset=True, RealWorldEnv.chunk_step keeps exact substep terminations."""
    from rlinf.envs.real.env import RealWorldEnv

    env = object.__new__(RealWorldEnv)
    env.num_envs = 1
    env.auto_reset = True
    env.ignore_terminations = False
    env.env = SimpleNamespace(envs=[])

    step_calls = []
    auto_reset_calls = []

    def fake_step(action, auto_reset=True):
        idx = len(step_calls)
        step_calls.append(idx)
        obs = {"states": torch.full((1, 2), float(idx))}
        reward = torch.tensor([1.0 if idx == 1 else 0.0])
        term = torch.tensor([idx == 1])
        trunc = torch.tensor([False])
        info = {"step_idx": idx}
        return obs, reward, term, trunc, info

    def fake_auto_reset(dones, final_obs, infos):
        auto_reset_calls.append(dones.tolist())
        reset_obs = {"states": torch.full((1, 2), -1.0)}
        infos = dict(infos)
        infos["final_observation"] = final_obs
        return reset_obs, infos

    env.step = fake_step
    env._handle_auto_reset = fake_auto_reset

    _, chunk_rewards, chunk_terms, chunk_truncs, _ = env.chunk_step(
        torch.zeros((1, 4, 2))
    )
    assert step_calls == [0, 1]
    assert auto_reset_calls == [[True]]
    assert torch.equal(chunk_rewards, torch.tensor([[0.0, 1.0, 0.0, 0.0]]))
    assert torch.equal(chunk_terms, torch.tensor([[False, True, False, False]]))
    assert torch.equal(chunk_truncs, torch.tensor([[False, False, False, False]]))


def test_td3_target_actions_tanh_no_double_squashing():
    """TD3 target policy smoothing must clamp tanh outputs instead of applying tanh twice."""
    torch.manual_seed(0)
    policy = FlexRLTMLPPolicy(
        prefix_dim=4,
        proprio_dim=2,
        action_dim=2,
        num_action_chunks=2,
        ref_num_action_chunks=2,
        actor_head_cfg={
            "name": "deterministic_mlp",
            "hidden_dims": [8],
            "action_bound": "tanh",
        },
        critic_head_cfg={"name": "multi_q_mlp", "hidden_dims": [8]},
    )
    with torch.no_grad():
        last_linear = policy.actor_head.mlp[-1]
        last_linear.weight.zero_()
        last_linear.bias.copy_(torch.tensor([5.0, -5.0, 5.0, -5.0]))

    cfg = OmegaConf.create(
        {
            "algorithm": {
                "loss_type": "rlt_td3",
                "target_policy_noise": 0.01,
                "target_noise_clip": 0.02,
                "q_weight": 1.0,
                "bc_weight": 1.0,
                "reference_dropout_prob": 0.5,
                "entropy_tuning": {"alpha_type": "fixed_alpha"},
            },
            "actor": {
                "model": {
                    "num_action_chunks": 2,
                    "action_dim": 2,
                    "actor_head": {"name": "deterministic_mlp", "action_bound": "tanh"},
                    "critic_head": {"name": "multi_q_mlp", "num_q_heads": 2},
                }
            },
        }
    )
    algo = RLTTD3Algorithm(cfg)
    obs = {
        "z_rl": torch.zeros((2, 4)),
        "proprio": torch.zeros((2, 2)),
        "ref_chunk": torch.zeros((2, 4)),
    }
    act = algo.target_actions(SimpleNamespace(target_model=policy), obs)
    # tanh(5) ~= 0.9999; double-tanh would compress into ~0.76.
    assert (act[:, 0] > 0.95).all()
    assert (act[:, 1] < -0.95).all()
    assert (act.abs() <= 1.0).all()


def test_rlt_mlp_policy_restored_with_unbounded_default_and_ac_learner():
    """RLTMLPPolicy defaults to action_bound='none' (#1998) and works with RLTACAlgorithm."""
    from rlinf.algorithms.rlt import build_rlt_algorithm
    from rlinf.models import get_model
    from rlinf.models.embodiment.mlp_policy.rlt_mlp_policy import RLTMLPPolicy

    cfg = OmegaConf.create(
        {
            "algorithm": {
                "loss_type": "rlt_ac",
                "q_weight": 0.1,
                "bc_weight": 5.0,
                "gamma": 0.96,
                "reference_dropout_prob": 0.5,
                "entropy_tuning": {"alpha_type": "fixed_alpha"},
            },
            "actor": {
                "model": {
                    "model_type": "rlt_mlp_policy",
                    "precision": "fp32",
                    "is_lora": False,
                    "load_to_device": False,
                    "z_dim": 4,
                    "proprio_dim": 2,
                    "action_dim": 2,
                    "num_action_chunks": 2,
                    "ref_num_action_chunks": 4,
                    "fixed_std": 0.001,
                    "add_q_head": True,
                    "q_head_type": "default",
                }
            },
        }
    )
    policy = get_model(cfg.actor.model)
    assert isinstance(policy, RLTMLPPolicy)
    assert policy.action_bound.mode == "none"

    target = torch.tensor([3.0, -3.0, 0.5, 5.0])
    with torch.no_grad():
        policy.actor_mean.weight.zero_()
        policy.actor_mean.bias.copy_(target)
    obs = {
        "z_rl": torch.zeros((2, 4)),
        "proprio": torch.zeros((2, 2)),
        "ref_chunk": torch.zeros((2, 4, 2)),
    }
    act, _, _ = policy.sac_forward(obs, deterministic=True)
    assert torch.allclose(act[0], target)

    # Explicit tanh/clamp bounds still work when requested.
    cfg_tanh = OmegaConf.merge(cfg, {"actor": {"model": {"action_bound": "tanh"}}})
    policy_tanh = get_model(cfg_tanh.actor.model)
    with torch.no_grad():
        policy_tanh.actor_mean.weight.zero_()
        policy_tanh.actor_mean.bias.copy_(target)
    act_tanh, _, _ = policy_tanh.sac_forward(obs, deterministic=True)
    assert torch.allclose(act_tanh[0], torch.tanh(target))

    # RLTACAlgorithm accepts rlt_mlp_policy without actor_head/critic_head; TD3 rejects it.
    algo = build_rlt_algorithm(cfg)
    assert isinstance(algo, RLTACAlgorithm)
    next_act = algo.target_actions(SimpleNamespace(model=policy), obs)
    assert next_act.shape == (2, 4)

    cfg_td3 = OmegaConf.merge(cfg, {"algorithm": {"loss_type": "rlt_td3"}})
    with pytest.raises(ValueError, match="requires a deterministic actor"):
        build_rlt_algorithm(cfg_td3)

    # Optional residual_to_ref adds ref_chunk skip connection directly to action_mean.
    cfg_res = OmegaConf.merge(cfg, {"actor": {"model": {"residual_to_ref": True}}})
    policy_res = get_model(cfg_res.actor.model)
    assert policy_res.residual_to_ref is True
    with torch.no_grad():
        policy_res.actor_mean.weight.zero_()
        policy_res.actor_mean.bias.copy_(torch.tensor([0.1, -0.2, 0.3, -0.4]))
    ref = torch.tensor(
        [[[1.0, 2.0], [3.0, 4.0], [9.0, 9.0], [9.0, 9.0]]] * 2,
        dtype=torch.float32,
    )
    obs_res = {
        "z_rl": torch.ones((2, 4)) * 5.0,
        "proprio": torch.zeros((2, 2)),
        "ref_chunk": ref,
    }
    act_res, _, _ = policy_res.sac_forward(
        obs_res,
        apply_reference_dropout=True,
        reference_dropout_prob=1.0,
        deterministic=True,
    )
    expected_res = torch.tensor([1.1, 1.8, 3.3, 3.6])
    assert torch.allclose(act_res[0], expected_res, atol=1e-6)
    sft_loss = policy_res.sft_forward(
        {"obs": obs_res, "action": expected_res.repeat(2, 1)}
    )
    assert torch.allclose(sft_loss, torch.zeros_like(sft_loss), atol=1e-6)

    # Bounded residual_scale caps |act - ref| via residual_scale * tanh(raw_mean).
    cfg_bounded = OmegaConf.merge(
        cfg,
        {"actor": {"model": {"residual_to_ref": True, "residual_scale": 0.2}}},
    )
    policy_bounded = get_model(cfg_bounded.actor.model)
    assert policy_bounded.residual_scale == pytest.approx(0.2)
    with torch.no_grad():
        policy_bounded.actor_mean.weight.zero_()
        policy_bounded.actor_mean.bias.copy_(torch.tensor([10.0, -10.0, 0.0, 5.0]))
    act_bounded, _, _ = policy_bounded.sac_forward(obs_res, deterministic=True)
    ref_flat = ref[0, :2].reshape(-1)
    assert torch.all((act_bounded[0] - ref_flat).abs() <= 0.2 + 1e-6)
    assert torch.allclose(
        act_bounded[0] - ref_flat,
        0.2 * torch.tanh(torch.tensor([10.0, -10.0, 0.0, 5.0])),
        atol=1e-6,
    )

    # Split bc_human_weight / bc_ref_weight prevents rare human interventions
    # from being drowned out by non-intervened reference steps.
    cfg_split = OmegaConf.merge(
        cfg,
        {"algorithm": {"bc_human_weight": 3.0, "bc_ref_weight": 0.35}},
    )
    algo_split = build_rlt_algorithm(cfg_split)
    split_batch = {
        "curr_obs": obs_res,
        "actions": torch.tensor(
            [[2.0, 2.0, 2.0, 2.0], [1.0, 2.0, 3.0, 4.0]], dtype=torch.float32
        ),
        "intervene_flags": torch.tensor([[True, False], [False, False]]),
    }
    ctx = SimpleNamespace(model=policy_res, target_model=policy_res, update_step=600)
    _, _, split_metrics = algo_split.actor_loss(ctx, split_batch)
    assert split_metrics["bc_human_weight"] == pytest.approx(3.0)
    assert split_metrics["bc_ref_weight"] == pytest.approx(0.35)
    assert split_metrics["weighted_bc"] == pytest.approx(
        3.0 * split_metrics["bc_human_loss"] + 0.35 * split_metrics["bc_ref_loss"],
        rel=1e-4,
    )


def test_flex_rlt_policy_and_package_exports():
    """FlexRLTMLPPolicy builds via model_type='flex_rlt_policy' and exports via flex_rlt pkg."""
    import rlinf.algorithms.flex_rlt as flex_rlt
    from rlinf.models import get_model
    from rlinf.models.embodiment.mlp_policy.flex_rlt_mlp_policy import (
        FlexRLTMLPPolicy,
    )

    assert flex_rlt.FlexRLTMLPPolicy is FlexRLTMLPPolicy
    assert hasattr(flex_rlt, "build_routing_gate")

    model_cfg = OmegaConf.create(
        {
            "model_type": "flex_rlt_policy",
            "precision": "fp32",
            "is_lora": False,
            "load_to_device": False,
            "z_dim": 4,
            "proprio_dim": 2,
            "action_dim": 2,
            "num_action_chunks": 2,
            "ref_num_action_chunks": 2,
            "actor_head": {"name": "fixed_std_mlp", "hidden_dims": [8]},
            "critic_head": {"name": "multi_q_mlp", "hidden_dims": [8]},
        }
    )
    m = get_model(model_cfg)
    assert isinstance(m, FlexRLTMLPPolicy)
