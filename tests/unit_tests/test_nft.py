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

"""NFT schedules, EMA state, and tensor objectives on CPU."""

import pytest
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from rlinf.algorithms.diffusion.nft import (
    build_nft_schedule,
    compute_nft_loss,
    get_nft_tau,
    nft_requires_ema,
    resample_nft_inputs,
    update_nft_ema,
)


@pytest.mark.parametrize("container", [list, tuple, OmegaConf.create])
@pytest.mark.parametrize(
    ("step", "expected"), [(0, 0.2), (2, 0.2), (4, 0.5), (6, 0.8), (8, 0.8)]
)
def test_nft_tau_schedule(container, step, expected):
    tau = container([0.2, 0.8, 2, 6])
    assert get_nft_tau(tau, step) == pytest.approx(expected)
    assert nft_requires_ema(tau)


@pytest.mark.parametrize("tau", [1.0, [1.0, 1.0, 0, 5]])
def test_nft_on_policy_tau_does_not_require_ema(tau):
    assert get_nft_tau(tau, 3) == 1.0
    assert not nft_requires_ema(tau)


def test_nft_tau_scalar_and_degenerate_schedule():
    assert get_nft_tau(0.4, 17) == 0.4
    assert nft_requires_ema(0.4)
    assert get_nft_tau([0.2, 0.8, 3, 3], 3) == 0.2
    assert get_nft_tau([0.2, 0.8, 3, 3], 4) == 0.8
    assert nft_requires_ema([1.0, 0.5, 2, 6])


@pytest.mark.parametrize("tau", [0.0, 0.25, 1.0])
def test_nft_ema_updates_floating_weights_and_copies_other_state(tau):
    weight = torch.tensor([1.0, 3.0], dtype=torch.float64)
    count = torch.tensor([2], dtype=torch.int64)
    state = {"weight": weight, "count": count, "tag": "old"}
    current = {
        "weight": torch.tensor([5.0, 7.0], requires_grad=True),
        "count": torch.tensor([9], dtype=torch.int64),
        "tag": "new",
    }
    update_nft_ema(state, current, tau)
    torch.testing.assert_close(
        weight, torch.tensor([1 + 4 * tau, 3 + 4 * tau], dtype=weight.dtype)
    )
    assert state["weight"] is weight
    assert state["count"] is count
    assert count.item() == 9
    assert state["tag"] == "new"
    assert not weight.requires_grad


@pytest.mark.parametrize("shape", [(2, 3, 4), (2, 3, 2, 2, 2)])
def test_nft_resampling_preserves_rng_order_and_broadcasts_schedule(shape):
    x0 = torch.arange(torch.tensor(shape).prod()).reshape(shape).float()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(43)
        expected_steps = torch.randint(0, 4, (2,))
        expected_noise = torch.randn_like(x0)
        torch.manual_seed(43)
        xcur, steps = resample_nft_inputs(x0, num_steps=4)
    schedule, timesteps = build_nft_schedule(
        steps, x0.device, x0.dtype, num_steps=4, ndim=x0.ndim
    )
    torch.testing.assert_close(schedule, torch.tensor([1.0, 0.75, 0.5, 0.25, 0.0]))
    torch.testing.assert_close(steps, expected_steps)
    assert timesteps.shape == (2,) + (1,) * (x0.ndim - 1)
    torch.testing.assert_close(xcur, (1 - timesteps) * x0 + timesteps * expected_noise)


def _reference_nft_loss(velocity, inputs, advantages, mask, config, schedule):
    """Evaluate the two candidates directly in the requested target space."""
    batch_size = velocity.shape[0]
    t = schedule[inputs["nft_step_index"]].reshape(batch_size, 1, 1)
    dt = (
        schedule[inputs["nft_step_index"]] - schedule[inputs["nft_step_index"] + 1]
    ).reshape(batch_size, 1, 1)
    safe_t = torch.where(t == 1, schedule[1], t)
    sigma2 = (
        t / (1 - safe_t) * inputs["nft_noise_level"].reshape(batch_size, 1, 1).square()
    )
    old = inputs["nft_v"].detach()
    delta = velocity - old
    beta = config.get("nft_beta", 1.0)
    x = inputs["nft_xcur"]
    target_space = config.get("nft_target_space", "xnext")
    target = inputs["nft_" + target_space]
    action_level = config.get("nft_gather_type", "action_level") == "action_level"
    dims = (-1,) if action_level else (-2, -1)
    reduction = config.get("nft_energy_reduction", "mean")
    scales = config.get("nft_weight_scale", 1.0)
    scales = (
        [float(scales), float(scales)] if isinstance(scales, (int, float)) else scales
    )

    def energy(candidate, scale):
        clean = x - candidate * t
        noise = x + candidate * (1 - t)
        if target_space == "x0":
            prediction = clean - sigma2 / 2 * noise
        else:
            prediction = clean * (1 - t + dt) + noise * (t - dt - sigma2 * dt / (2 * t))
        error = (prediction - target).square() * scale
        return error.mean(dims) if reduction == "mean" else error.sum(dims)

    positive = energy(old + beta * delta, scales[0])
    negative = energy(old - beta * delta, scales[1])
    advantage = advantages.reshape(batch_size, -1)
    if not action_level:
        advantage = advantage[:, 0]
        mask = mask.reshape(batch_size, -1)[:, 0]
    else:
        advantage = advantage.expand_as(positive)
        mask = mask.reshape(batch_size, -1).expand_as(positive)
    if config.get("adv_type", "raw") != "raw":
        maximum = config.get("adv_clip_max", 1.0)
        advantage = (advantage.clamp(-maximum, maximum) + maximum) / (2 * maximum)
    if config.get("nft_loss_form", "dpo") == "dpo":
        per_item = F.softplus(
            config.get("dpo_beta", 1.0)
            / 2
            * (2 * advantage - 1)
            * (positive - negative)
        )
    else:
        scale = config.get("adv_clip_max", 1.0) / beta
        per_item = (advantage * positive + (1 - advantage) * negative) * scale
        clip = config.get("nft_clip_ratio")
        if clip is not None:
            delta_norm = delta.square().sum(dims, keepdim=True).sqrt().clamp_min(1e-8)
            old_norm = old.square().sum(dims, keepdim=True).sqrt().clamp_min(1e-8)
            coefficient = (clip * old_norm / delta_norm).clamp(max=1)
            clipped = torch.where(
                coefficient < 1, (delta * coefficient).detach(), delta
            )
            clipped_pos = energy(old + beta * clipped, scales[0])
            clipped_neg = energy(old - beta * clipped, scales[1])
            per_item = torch.maximum(
                per_item,
                (advantage * clipped_pos + (1 - advantage) * clipped_neg) * scale,
            )
    return (per_item * mask).sum() / mask.sum()


@pytest.mark.parametrize("target_space", ["x0", "xnext"])
@pytest.mark.parametrize("gather_type", ["action_level", "chunk_level"])
@pytest.mark.parametrize("energy_reduction", ["mean", "sum"])
@pytest.mark.parametrize("adv_type", ["raw", "grpo"])
@pytest.mark.parametrize("loss_form,clip", [("dpo", None), ("mse", None), ("mse", 0.1)])
@pytest.mark.parametrize("noise_level", [0.0, 0.3])
def test_nft_objective_and_gradient_match_candidate_energies(
    target_space, gather_type, energy_reduction, adv_type, loss_form, clip, noise_level
):
    generator = torch.Generator().manual_seed(71)
    inputs = {
        key: torch.randn(2, 2, 3, generator=generator, dtype=torch.float64)
        for key in ("nft_xcur", "nft_v", "nft_x0", "nft_xnext")
    }
    inputs["nft_v"].requires_grad_(True)
    inputs["nft_step_index"] = torch.tensor([0, 2])
    inputs["nft_noise_level"] = torch.full((2,), noise_level, dtype=torch.float64)
    velocity = torch.randn(
        2, 2, 3, generator=generator, dtype=torch.float64, requires_grad=True
    )
    reference_velocity = velocity.detach().clone().requires_grad_()
    advantages = (
        torch.tensor([[-2.0], [0.7]])
        if adv_type == "grpo"
        else torch.tensor([[0.1], [0.7]])
    )
    mask = torch.tensor([[True], [False]])
    config = OmegaConf.create(
        {
            "nft_target_space": target_space,
            "nft_gather_type": gather_type,
            "nft_energy_reduction": energy_reduction,
            "adv_type": adv_type,
            "adv_clip_max": 1.5,
            "nft_beta": 0.6,
            "dpo_beta": 0.8,
            "nft_loss_form": loss_form,
            "nft_clip_ratio": clip,
            "nft_weight_mode": "constant",
            "nft_weight_scale": [0.7, 1.3],
        }
    )
    schedule, _ = build_nft_schedule(
        inputs["nft_step_index"], velocity.device, velocity.dtype, num_steps=4
    )
    loss, metrics = compute_nft_loss(
        velocity, inputs, advantages, mask, schedule=schedule, config=config
    )
    expected = _reference_nft_loss(
        reference_velocity, inputs, advantages, mask, config, schedule
    )
    torch.testing.assert_close(loss, expected)
    loss.backward()
    expected.backward()
    torch.testing.assert_close(velocity.grad, reference_velocity.grad)
    assert inputs["nft_v"].grad is None
    assert metrics["actor/nft_loss"] == pytest.approx(expected.item())
    assert ("actor/clip_loss_frac" in metrics) == (clip is not None)


@pytest.mark.parametrize(
    "mode", ["constant", "t", "1-t", "inv_t2", "inv_t3", "sigma", "adaptive", "auto"]
)
@pytest.mark.parametrize("noise_level", [0.0, 0.3])
def test_nft_energy_weights_and_detached_adaptive_gradient(mode, noise_level):
    velocity = torch.tensor([[[0.3, -0.4]]], dtype=torch.float64, requires_grad=True)
    old = torch.tensor([[[0.1, 0.2]]], dtype=torch.float64)
    inputs = {
        "nft_xcur": torch.zeros_like(old),
        "nft_x0": torch.ones_like(old),
        "nft_v": old,
        "nft_step_index": torch.tensor([1]),
        "nft_noise_level": torch.tensor([noise_level], dtype=torch.float64),
    }
    schedule, _ = build_nft_schedule(
        inputs["nft_step_index"], velocity.device, velocity.dtype, num_steps=4
    )
    config = OmegaConf.create(
        {"nft_target_space": "x0", "nft_weight_mode": mode, "nft_loss_form": "mse"}
    )
    loss, metrics = compute_nft_loss(
        velocity,
        inputs,
        torch.ones(1, 1),
        torch.ones(1, 1, dtype=torch.bool),
        schedule=schedule,
        config=config,
    )
    t = 0.75
    sigma2 = t / (1 - t) * noise_level**2
    prediction = -velocity * t - sigma2 / 2 * velocity * (1 - t)
    error = prediction - 1
    effective_mode = (
        ("adaptive" if noise_level == 0 else "sigma") if mode == "auto" else mode
    )
    weight = {
        "constant": 1.0,
        "t": t**2,
        "1-t": (1 - t) ** 2,
        "inv_t2": 1 / (t**2 + 1e-4),
        "inv_t3": 1 / (t**3 + 1e-4),
        "sigma": 1 / (0.25 * sigma2 + 1e-4),
        "adaptive": 1 / error.detach().abs().mean().clamp_min(1e-5),
    }[effective_mode]
    expected = (error.square() * weight).mean()
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(
        torch.autograd.grad(loss, velocity)[0],
        torch.autograd.grad(expected, velocity)[0],
    )
    assert metrics["actor/E_pos_mean"] == pytest.approx(expected.item())


@pytest.mark.parametrize("shape", [(2, 3, 4), (2, 3, 2, 2, 2)])
@pytest.mark.parametrize("gather_type", ["action_level", "chunk_level"])
def test_nft_all_masked_loss_has_zero_gradient_for_action_and_video_batches(
    shape, gather_type
):
    velocity = torch.full(shape, 0.2, requires_grad=True)
    inputs = {
        "nft_xcur": torch.zeros(shape),
        "nft_x0": torch.ones(shape),
        "nft_v": torch.zeros(shape),
        "nft_step_index": torch.tensor([0, 1]),
        "nft_noise_level": torch.zeros(2),
    }
    schedule, _ = build_nft_schedule(
        inputs["nft_step_index"], velocity.device, velocity.dtype, num_steps=4
    )
    loss, metrics = compute_nft_loss(
        velocity,
        inputs,
        torch.ones(2, 1),
        torch.zeros(2, 1, dtype=torch.bool),
        schedule=schedule,
        config=OmegaConf.create(
            {"nft_target_space": "x0", "nft_gather_type": gather_type}
        ),
    )
    loss.backward()
    assert loss.item() == 0
    assert torch.count_nonzero(velocity.grad) == 0
    assert metrics["actor/E_pos_mean_pos_only"] == 0
    assert metrics["actor/E_neg_mean_neg_only"] == 0


def test_nft_action_signals_mask_individual_actions_and_slice_rollout_targets():
    velocity = torch.full((2, 2, 3), 0.2, dtype=torch.float64, requires_grad=True)
    inputs = {
        "nft_xcur": torch.zeros(2, 3, 3, dtype=torch.float64),
        "nft_x0": torch.ones(2, 3, 3, dtype=torch.float64),
        "nft_v": torch.zeros(2, 3, 3, dtype=torch.float64),
        "nft_step_index": torch.tensor([2, 2]),
        "nft_noise_level": torch.zeros(2, dtype=torch.float64),
    }
    advantages = torch.tensor([[1.0, 0.0], [0.25, 0.75]], dtype=torch.float64)
    mask = torch.tensor([[True, False], [False, True]])
    config = OmegaConf.create(
        {
            "nft_target_space": "x0",
            "nft_loss_form": "mse",
            "nft_weight_mode": "constant",
        }
    )
    schedule, _ = build_nft_schedule(
        inputs["nft_step_index"], velocity.device, velocity.dtype, num_steps=4
    )
    loss, _ = compute_nft_loss(
        velocity, inputs, advantages, mask, schedule=schedule, config=config
    )
    positive = (-0.5 * velocity - 1).square().mean(-1)
    negative = (0.5 * velocity - 1).square().mean(-1)
    expected = ((advantages * positive + (1 - advantages) * negative) * mask).sum() / 2
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert torch.count_nonzero(velocity.grad[~mask]) == 0
    assert torch.count_nonzero(velocity.grad[mask]) == 6


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"nft_loss_form": "unknown"}, "Unsupported nft_loss_form"),
        ({"nft_target_space": "unknown"}, "Unsupported nft_target_space"),
        ({"nft_gather_type": "unknown"}, "Unsupported nft_gather_type"),
        ({"nft_weight_scale": [1.0]}, "nft_weight_scale list"),
    ],
)
def test_nft_objective_rejects_unsupported_settings(settings, message):
    inputs = {
        "nft_xcur": torch.zeros(2, 2, 3),
        "nft_x0": torch.ones(2, 2, 3),
        "nft_v": torch.zeros(2, 2, 3),
        "nft_step_index": torch.tensor([1, 2]),
        "nft_noise_level": torch.zeros(2),
    }
    config = OmegaConf.create({"nft_target_space": "x0", **settings})
    schedule, _ = build_nft_schedule(
        inputs["nft_step_index"], torch.device("cpu"), torch.float32, num_steps=4
    )
    with pytest.raises(ValueError, match=message):
        compute_nft_loss(
            torch.zeros(2, 2, 3),
            inputs,
            torch.ones(2, 1),
            torch.ones(2, 1, dtype=torch.bool),
            schedule=schedule,
            config=config,
        )


@pytest.mark.parametrize(
    ("case_name", "rollout_match", "fsdp_overrides", "expect_applied"),
    [
        ("openpi_fsdp_rollout_true", True, {}, True),
        ("openpi_fsdp_rollout_false", False, {}, True),
        ("openpi_fsdp_no_rollout_section", None, {}, True),
        ("openpi_fsdp_padded_strategy_skipped", False, {"strategy": " fsdp "}, False),
        (
            "root_cast_enabled_skipped",
            False,
            {
                "mixed_precision": {
                    "param_dtype": "bf16",
                    "reduce_dtype": "fp32",
                    "buffer_dtype": "fp32",
                    "cast_forward_inputs": True,
                    "cast_root_forward_inputs": True,
                },
                "wrappers": {},
                "mixed_precision_policies": {},
                "mixed_precision_rules": {},
            },
            False,
        ),
        (
            "amp_autocast_enabled_skipped",
            False,
            {"amp_autocast": {"enabled": True}},
            False,
        ),
        (
            "fsdp2_skipped",
            False,
            {"strategy": "fsdp2"},
            False,
        ),
        (
            "no_mixed_precision_skipped",
            False,
            {
                "mixed_precision": {
                    "param_dtype": None,
                    "reduce_dtype": None,
                    "buffer_dtype": None,
                    "cast_forward_inputs": False,
                    "cast_root_forward_inputs": False,
                },
                "wrappers": {},
                "mixed_precision_policies": {},
                "mixed_precision_rules": {},
            },
            False,
        ),
    ],
)
def test_nft_recompute_v_old_cached_ref_model_mixed_precision(
    monkeypatch, case_name, rollout_match, fsdp_overrides, expect_applied
):
    import torch.nn as nn

    import rlinf.hybrid_engines.fsdp.mixed_precision as mp_mod
    import rlinf.workers.actor.fsdp_nft_policy_worker as nft_worker_mod
    from rlinf.workers.actor.fsdp_nft_policy_worker import EmbodiedNFTFSDPPolicy

    class TinyNFTModel(nn.Module):
        _no_split_modules = ["Linear"]

        def __init__(self):
            super().__init__()
            self.backbone = nn.Linear(4, 4)
            self.head = nn.Linear(4, 4)

        def forward(self, *, forward_type, forward_inputs, nft_inputs, compute_values):
            x = nft_inputs["x_t"].to(self.backbone.weight.dtype)
            h = self.backbone(x)
            return {"v_theta": self.head(h)}

    monkeypatch.setattr(nft_worker_mod, "clear_memory", lambda sync=True: None)
    seen_requires_grad: list[list[bool]] = []
    orig_apply_mixed_precision = mp_mod.apply_mixed_precision

    def spy_apply_mixed_precision(model, actor_cfg):
        seen_requires_grad.append([p.requires_grad for p in model.parameters()])
        return orig_apply_mixed_precision(model, actor_cfg)

    monkeypatch.setattr(mp_mod, "apply_mixed_precision", spy_apply_mixed_precision)

    fsdp_cfg = {
        "strategy": "fsdp",
        "use_orig_params": True,
        "amp_autocast": {"enabled": False},
        "mixed_precision": {
            "param_dtype": "bf16",
            "reduce_dtype": "fp32",
            "buffer_dtype": "fp32",
            "cast_forward_inputs": False,
            "cast_root_forward_inputs": False,
        },
        "wrappers": {"head": {"module_names": ["head"]}},
        "mixed_precision_policies": {
            "fp32": {
                "param_dtype": "fp32",
                "reduce_dtype": "fp32",
                "buffer_dtype": "fp32",
            }
        },
        "mixed_precision_rules": {"head": "fp32"},
    }
    fsdp_cfg.update(fsdp_overrides)
    cfg_dict = {
        "actor": {
            "micro_batch_size": 2,
            "model": {"model_type": "openpi", "is_lora": False},
            "fsdp_config": fsdp_cfg,
        },
    }
    if rollout_match is not None:
        cfg_dict["rollout"] = {"match_actor_precision": rollout_match}

    from testing_workers import build_local_embodied_fsdp_actor

    source_model = TinyNFTModel()
    init_cfg_dict = dict(cfg_dict)
    raw_strategy = fsdp_cfg.get("strategy")
    if isinstance(raw_strategy, str) and raw_strategy != raw_strategy.strip():
        init_cfg_dict = OmegaConf.to_container(
            OmegaConf.create(cfg_dict), resolve=False
        )
        init_cfg_dict["actor"]["fsdp_config"]["strategy"] = raw_strategy.strip()
    worker = build_local_embodied_fsdp_actor(EmbodiedNFTFSDPPolicy, init_cfg_dict)
    if isinstance(raw_strategy, str) and raw_strategy != raw_strategy.strip():
        worker.cfg.actor.fsdp_config.strategy = raw_strategy
    worker.is_weight_offloaded = True
    worker._cached_ref_model = None
    worker._get_current_nft_tau = lambda: 0.5
    worker.model_provider_func = lambda: TinyNFTModel()
    worker.get_rollout_state_dict = lambda: {
        k: v.detach().clone() for k, v in source_model.state_dict().items()
    }
    worker._slice_forward_inputs = lambda fi, start, end: {}

    xcur = torch.randn(2, 4, dtype=torch.float32)
    t = torch.full((2,), 0.5, dtype=torch.float32)
    v_old = worker._recompute_v_old({}, xcur, t)

    assert v_old.shape == (2, 4), case_name
    assert v_old.dtype == torch.float32, case_name
    cached_ref_model = worker._cached_ref_model
    assert cached_ref_model is not None
    if expect_applied:
        assert len(seen_requires_grad) == 1
        assert all(seen_requires_grad[0])
    else:
        assert seen_requires_grad == []
    assert all(not p.requires_grad for p in cached_ref_model.parameters())
    assert not cached_ref_model.training
    expected_backbone_dtype = torch.bfloat16 if expect_applied else torch.float32
    assert cached_ref_model.backbone.weight.dtype == expected_backbone_dtype
    assert cached_ref_model.head.weight.dtype == torch.float32

    # A second call must reuse _cached_ref_model without re-applying hooks.
    v_old_second = worker._recompute_v_old({}, xcur, t)
    assert v_old_second.shape == (2, 4)
    assert v_old_second.dtype == torch.float32
    assert worker._cached_ref_model is cached_ref_model
    assert len(seen_requires_grad) == (1 if expect_applied else 0)


def test_init_nft_ema_state_normalizes_wrapper_prefixes_on_both_sides():
    from rlinf.algorithms.diffusion.nft import init_nft_ema_state

    wrapped_state = {
        "omni.net._checkpoint_wrapped_module.w": torch.ones(2, dtype=torch.bfloat16),
        "omni.net.frozen": torch.ones(2, dtype=torch.bfloat16),
    }
    ema = init_nft_ema_state(
        wrapped_state,
        ["omni.net._checkpoint_wrapped_module.w"],
        use_fp32=True,
    )
    assert ema["omni.net._checkpoint_wrapped_module.w"].dtype == torch.float32
    assert ema["omni.net.frozen"].dtype == torch.bfloat16

    unwrapped_state = {
        "omni.net.w": torch.ones(2, dtype=torch.bfloat16),
    }
    ema_unwrapped = init_nft_ema_state(
        unwrapped_state,
        ["omni.net._orig_mod.w"],
        use_fp32=True,
    )
    assert ema_unwrapped["omni.net.w"].dtype == torch.float32


@pytest.mark.parametrize("gather_type", ["action_level", "chunk_level"])
@pytest.mark.parametrize("loss_form", ["dpo", "mse"])
def test_nft_loss_masks_unexecuted_actions_with_valid_action_mask(
    gather_type, loss_form
):
    velocity = torch.full((2, 4, 3), 0.11, dtype=torch.float64)
    velocity[0, 2:, :] = 50.0
    velocity = velocity.clone().detach().requires_grad_(True)
    old = torch.full((2, 4, 3), 0.1, dtype=torch.float64)
    old[0, 2:, :] = -40.0
    inputs = {
        "nft_xcur": torch.zeros(2, 4, 3, dtype=torch.float64),
        "nft_x0": torch.ones(2, 4, 3, dtype=torch.float64),
        "nft_v": old,
        "nft_step_index": torch.tensor([1, 2]),
        "nft_noise_level": torch.tensor([0.0, 0.0], dtype=torch.float64),
    }
    schedule, _ = build_nft_schedule(
        inputs["nft_step_index"], velocity.device, velocity.dtype, num_steps=4
    )
    valid_action_mask = torch.tensor(
        [[True, True, False, False], [True, True, True, True]], dtype=torch.bool
    )
    config = OmegaConf.create(
        {
            "nft_target_space": "x0",
            "nft_gather_type": gather_type,
            "nft_weight_mode": "adaptive",
            "nft_loss_form": loss_form,
            "nft_clip_ratio": 0.5 if loss_form == "mse" else None,
        }
    )

    loss, metrics = compute_nft_loss(
        velocity,
        inputs,
        torch.tensor([[1.0], [0.0]], dtype=torch.float64),
        torch.ones((2, 1), dtype=torch.bool),
        schedule=schedule,
        config=config,
        valid_action_mask=valid_action_mask,
    )
    loss.backward()

    if loss_form == "mse":
        assert metrics["actor/clip_frac"] == pytest.approx(0.0)
    assert torch.equal(velocity.grad[0, 2:], torch.zeros(2, 3, dtype=torch.float64))
    assert velocity.grad[0, :2].abs().sum().item() > 0.0
    assert velocity.grad[1].abs().sum().item() > 0.0

    # Logged NFT metrics must not be distorted by padded tail slots.
    clean_velocity = torch.full((2, 4, 3), 0.11, dtype=torch.float64)
    clean_old = torch.full((2, 4, 3), 0.1, dtype=torch.float64)
    clean_inputs = {**inputs, "nft_v": clean_old}
    clean_loss, clean_metrics = compute_nft_loss(
        clean_velocity,
        clean_inputs,
        torch.tensor([[1.0], [0.0]], dtype=torch.float64),
        torch.ones((2, 1), dtype=torch.bool),
        schedule=schedule,
        config=config,
        valid_action_mask=valid_action_mask,
    )
    assert loss.item() == pytest.approx(clean_loss.item())
    for key in (
        "actor/delta_v_norm",
        "actor/E_pos_mean",
        "actor/E_neg_mean",
        "actor/delta_E_mean",
        "actor/clip_frac",
    ):
        assert metrics[key] == pytest.approx(clean_metrics[key])

    # actor/clip_frac must also respect loss_mask (excluding filtered-out rows).
    if loss_form == "mse":
        masked_velocity = torch.full((2, 4, 3), 0.105, dtype=torch.float64)
        masked_velocity[1] = 10.0  # clipped, but excluded by loss_mask[1]=False
        masked_old = torch.full((2, 4, 3), 0.1, dtype=torch.float64)
        masked_inputs = {**inputs, "nft_v": masked_old}
        _, masked_metrics = compute_nft_loss(
            masked_velocity,
            masked_inputs,
            torch.tensor([[1.0], [1.0]], dtype=torch.float64),
            torch.tensor([[True], [False]], dtype=torch.bool),
            schedule=schedule,
            config=OmegaConf.create(
                {
                    "nft_target_space": "x0",
                    "nft_gather_type": gather_type,
                    "nft_weight_mode": "adaptive",
                    "nft_loss_form": "mse",
                    "nft_clip_ratio": 0.1,
                }
            ),
            valid_action_mask=torch.ones((2, 4), dtype=torch.bool),
        )
        assert masked_metrics["actor/clip_frac"] == pytest.approx(0.0)
