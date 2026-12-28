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
    from contextlib import nullcontext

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

        def prepare_reference_model(self) -> None:
            return None

        def forward(
            self, *, forward_type, forward_inputs, velocity_inputs, compute_values
        ):
            x = velocity_inputs["x_t"].to(self.backbone.weight.dtype)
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

    source_model = TinyNFTModel()
    worker = EmbodiedNFTFSDPPolicy.__new__(EmbodiedNFTFSDPPolicy)
    worker.cfg = OmegaConf.create(cfg_dict)
    worker.device = torch.device("cpu")
    worker.amp_context = nullcontext()
    worker.model = source_model
    worker.is_weight_offloaded = True
    worker._cached_ref_model = None
    worker._rollout_ema = None
    worker.model_provider_func = lambda: TinyNFTModel()
    ref_state = {k: v.detach().clone() for k, v in source_model.state_dict().items()}

    xcur = torch.randn(2, 4, dtype=torch.float32)
    t = torch.full((2,), 0.5, dtype=torch.float32)
    v_old = worker.replay_velocities({}, xcur, t, reference_state_dict=ref_state)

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
    v_old_second = worker.replay_velocities({}, xcur, t, reference_state_dict=ref_state)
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


class _TinyDiffusionVelocityPolicy(torch.nn.Module):
    """Minimal velocity policy with dropout and executed-chunk slicing."""

    def __init__(self, scale: float = 1.0) -> None:
        super().__init__()
        self.config = type("Cfg", (), {"num_steps": 4})()
        self.scale = torch.nn.Parameter(torch.full((1,), scale, dtype=torch.float32))
        self.dropout = torch.nn.Dropout(p=0.5)
        self.reference_prepared = False
        self.calls: list[dict] = []

    def prepare_reference_model(self) -> None:
        self.reference_prepared = True

    def forward(
        self,
        forward_type,
        forward_inputs,
        velocity_inputs,
        compute_values: bool = False,
        executed_only: bool = False,
        env_name: str | None = None,
    ):
        from rlinf.models.embodiment.base_policy import ForwardType

        assert forward_type == ForwardType.VELOCITY
        self.calls.append(
            {
                "training": self.training,
                "compute_values": compute_values,
                "executed_only": executed_only,
                "env_name": env_name,
                "forward_input_keys": set(forward_inputs),
            }
        )
        x_t = velocity_inputs["x_t"]
        v = self.dropout(x_t) * self.scale + forward_inputs["cond"].unsqueeze(-1)
        if executed_only:
            v = v[:, :2]
        return {"v_theta": v}


def _cpu_worker_platform():
    from types import SimpleNamespace

    return SimpleNamespace(
        current_device=lambda: torch.device("cpu"),
        synchronize=lambda: None,
        ipc_collect=lambda: None,
        empty_cache=lambda: None,
    )


def test_rollout_ema_lifecycle_and_device_resolution(monkeypatch):
    from rlinf.scheduler.worker.worker import Worker
    from rlinf.workers.actor.fsdp_nft_policy_worker import _RolloutEMA

    ema = _RolloutEMA([0.25, 1.0, 0, 2], use_fp32=True)
    initial = {
        "w": torch.tensor([1.0, 3.0], dtype=torch.bfloat16),
        "frozen": torch.tensor([2.0], dtype=torch.bfloat16),
        "meta": "v0",
    }
    ema.initialize(initial, ["w"])
    assert ema.state_dict["w"].dtype == torch.float32
    assert ema.state_dict["frozen"].dtype == torch.bfloat16
    assert ema.active(0)
    assert not ema.active(2)

    ema.update(
        {
            "w": torch.tensor([5.0, 7.0], dtype=torch.bfloat16),
            "frozen": torch.tensor([4.0], dtype=torch.bfloat16),
            "meta": "v1",
        },
        version=0,
    )
    torch.testing.assert_close(ema.state_dict["w"], torch.tensor([2.0, 4.0]))
    assert ema.state_dict["meta"] == "v1"

    ema.offload()
    assert ema.state_dict["w"].device.type == "cpu"

    monkeypatch.setattr(Worker, "torch_device_type", "cpu")
    ema.load(0)
    assert ema.state_dict["w"].device.type == "cpu"
    ema.load(torch.device("cpu"))
    ema.load("cpu")

    # Non-CUDA integer device_id resolves through Worker.torch_device_type, not cuda:<id>.
    monkeypatch.setattr(Worker, "torch_device_type", "meta")
    ema.load(0)
    assert ema.state_dict["w"].device.type == "meta"
    assert ema.state_dict["frozen"].device.type == "meta"


def test_rollout_ema_checkpoint_save_load_and_validation(tmp_path):
    from datetime import timedelta

    import torch.distributed as dist

    from rlinf.workers.actor.fsdp_nft_policy_worker import _RolloutEMA

    dist.init_process_group(
        "gloo",
        init_method=f"file://{tmp_path / 'ema_pg'}",
        rank=0,
        world_size=1,
        timeout=timedelta(seconds=30),
    )
    try:
        ema = _RolloutEMA(0.5, use_fp32=True)
        ema.initialize({"w": torch.tensor([1.0, 2.0], dtype=torch.bfloat16)}, ["w"])

        warnings: list[str] = []
        reinit_calls: list[bool] = []
        ema.load_checkpoint(
            str(tmp_path / "missing"),
            reinit_fn=lambda: reinit_calls.append(True),
            log_warning=warnings.append,
        )
        assert len(warnings) == 1 and reinit_calls == [True]

        ckpt_dir = tmp_path / "ckpt"
        ckpt_dir.mkdir()
        ema.save(str(ckpt_dir), rank=0)
        assert (ckpt_dir / ema.filename).is_file()
        assert not (ckpt_dir / (ema.filename + ".tmp")).exists()

        ema.state_dict["w"].zero_()
        ema.load_checkpoint(
            str(ckpt_dir),
            reinit_fn=lambda: reinit_calls.append(True),
            log_warning=warnings.append,
        )
        torch.testing.assert_close(ema.state_dict["w"], torch.tensor([1.0, 2.0]))

        # Key mismatch.
        torch.save({"other": torch.zeros(2)}, ckpt_dir / ema.filename)
        with pytest.raises(ValueError, match="keys do not match"):
            ema.load_checkpoint(
                str(ckpt_dir), reinit_fn=lambda: None, log_warning=lambda _: None
            )

        # Shape mismatch.
        torch.save({"w": torch.zeros(3)}, ckpt_dir / ema.filename)
        with pytest.raises(ValueError, match="expected shape"):
            ema.load_checkpoint(
                str(ckpt_dir), reinit_fn=lambda: None, log_warning=lambda _: None
            )

        # Dtype mismatch.
        torch.save({"w": torch.zeros(2, dtype=torch.int64)}, ckpt_dir / ema.filename)
        with pytest.raises(ValueError, match="expected shape"):
            ema.load_checkpoint(
                str(ckpt_dir), reinit_fn=lambda: None, log_warning=lambda _: None
            )
    finally:
        dist.destroy_process_group()


def test_replay_velocities_multi_step_executed_only_reference_amp_and_rollback(
    monkeypatch,
):
    from rlinf.scheduler.worker.worker import Worker
    from rlinf.workers.actor.fsdp_nft_policy_worker import EmbodiedNFTFSDPPolicy

    platform = _cpu_worker_platform()
    monkeypatch.setattr(Worker, "torch_platform", platform)

    class _TrackingAmp:
        def __init__(self) -> None:
            self.entries = 0

        def __enter__(self) -> None:
            self.entries += 1

        def __exit__(self, *args) -> None:
            return None

    amp_ctx = _TrackingAmp()
    actor = object.__new__(EmbodiedNFTFSDPPolicy)
    actor.cfg = OmegaConf.create({"actor": {"micro_batch_size": 2}})
    actor.device = torch.device("cpu")
    actor.torch_platform = platform
    actor.amp_context = amp_ctx
    actor.is_weight_offloaded = False
    actor._cached_ref_model = None
    actor._rollout_ema = None
    actor.model = _TinyDiffusionVelocityPolicy(scale=2.0)
    actor.model.train()

    offload_calls: list[str] = []

    def _offload(offload_grad: bool = False) -> None:
        actor.is_weight_offloaded = True
        offload_calls.append("offload")

    def _load(device_id, load_grad: bool = False) -> None:
        actor.is_weight_offloaded = False
        offload_calls.append("load")

    actor.offload_param_and_grad = _offload
    actor.load_param_and_grad = _load
    actor.model_provider_func = lambda: _TinyDiffusionVelocityPolicy(scale=0.0)

    cond = {
        "cond": torch.tensor([[0.5, 1.0, 1.5, 2.0]]).expand(3, -1).clone(),
        "nft_joint_x0": torch.zeros(3, 4),
        "nft_joint_noise": torch.ones(3, 4),
        "nft_x0": torch.zeros(3, 4, 3),
        "nft_xcur": torch.zeros(3, 4, 3),
        "nft_v": torch.zeros(3, 4, 3),
        "nft_step_index": torch.zeros(3, dtype=torch.long),
        "chains": torch.zeros(3, 2, 4, 3),
        "action": torch.zeros(3, 2, 3),
        "art_anchor": torch.zeros(3, 4, 3),
    }
    states_multi = torch.arange(3 * 2 * 4 * 3, dtype=torch.float32).reshape(3, 2, 4, 3)
    timesteps_multi = torch.tensor([[0.8, 0.4], [0.6, 0.2], [0.9, 0.1]])

    online = actor.replay_velocities(
        cond,
        states_multi,
        timesteps_multi,
        executed_only=True,
        compute_values=True,
        env_name="env_a",
    )
    assert online.shape == (3, 2, 2, 3)
    assert actor.model.training is True
    assert all(not call["training"] for call in actor.model.calls)
    assert all(call["env_name"] == "env_a" for call in actor.model.calls)
    assert all(call["compute_values"] is True for call in actor.model.calls)
    assert all(
        call["forward_input_keys"] == {"cond", "nft_joint_x0", "nft_joint_noise"}
        for call in actor.model.calls
    )
    assert amp_ctx.entries == 4

    # Single-step online replay squeezes the timestep axis and matches step 0.
    online_single = actor.replay_velocities(
        cond,
        states_multi[:, 0],
        timesteps_multi[:, 0],
        executed_only=True,
        compute_values=True,
        env_name="env_a",
    )
    assert online_single.shape == (3, 2, 3)
    torch.testing.assert_close(online_single, online[:, 0])

    # Reference replay uses eval() + amp_context and matches online replay for same weights.
    amp_ctx.entries = 0
    ref_state = {k: v.detach().clone() for k, v in actor.model.state_dict().items()}
    replayed_ref = actor.replay_velocities(
        cond,
        states_multi,
        timesteps_multi,
        reference_state_dict=ref_state,
        executed_only=True,
        env_name="env_a",
    )
    torch.testing.assert_close(replayed_ref, online)
    assert actor._cached_ref_model is not None
    assert actor._cached_ref_model.reference_prepared is True
    assert amp_ctx.entries == 4
    assert offload_calls == ["offload", "load"]
    assert actor.is_weight_offloaded is False

    # Empty batches return empty tensors without crashing.
    empty_single = actor.replay_velocities(
        {"cond": torch.empty(0, 4)}, torch.empty(0, 4, 3), torch.empty(0)
    )
    assert empty_single.shape == (0, 4, 3)
    empty_multi = actor.replay_velocities(
        {"cond": torch.empty(0, 4)}, torch.empty(0, 2, 4, 3), torch.empty(0, 2)
    )
    assert empty_multi.shape == (0, 2, 4, 3)

    # Setup exception still rolls back weight offload state.
    actor._cached_ref_model = None
    offload_calls.clear()

    def _failing_provider():
        raise RuntimeError("provider failed")

    actor.model_provider_func = _failing_provider
    with pytest.raises(RuntimeError, match="provider failed"):
        actor.replay_velocities(
            cond,
            states_multi[:, 0],
            timesteps_multi[:, 0],
            reference_state_dict=ref_state,
        )
    assert offload_calls == ["offload", "load"]
    assert actor.is_weight_offloaded is False


def test_nft_worker_run_training_updates_ema_and_clears_rollout_batches(monkeypatch):
    import inspect
    from contextlib import nullcontext

    from rlinf.scheduler.worker.worker import Worker
    from rlinf.workers.actor.fsdp_nft_policy_worker import (
        EmbodiedNFTFSDPPolicy,
        _RolloutEMA,
    )

    platform = _cpu_worker_platform()
    monkeypatch.setattr(Worker, "torch_platform", platform)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)

    actor = object.__new__(EmbodiedNFTFSDPPolicy)
    actor._rank, actor._world_size, actor.version = 0, 1, 0
    actor.device, actor.torch_platform = torch.device("cpu"), platform
    actor.enable_sft_co_train = False
    actor.cfg = OmegaConf.create(
        {
            "actor": {
                "seed": 42,
                "micro_batch_size": 2,
                "global_batch_size": 2,
            },
            "algorithm": {
                "nft_tau": [0.5, 1.0, 0, 1],
                "nft_xcur_source": "rollout",
                "recompute_v": True,
                "nft_target_space": "x0",
                "nft_loss_form": "mse",
                "nft_weight_mode": "constant",
                "update_epoch": 1,
            },
        }
    )
    actor.model = _TinyDiffusionVelocityPolicy(scale=1.0)
    actor.optimizer = torch.optim.SGD(actor.model.parameters(), lr=0.1)
    actor.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(actor.optimizer, lambda _: 1)
    actor.amp_context = nullcontext()
    actor.grad_scaler = torch.amp.GradScaler("cpu", enabled=False)
    actor.is_weight_offloaded, actor.is_optimizer_offloaded = False, False
    actor._cached_ref_model = None
    actor.before_micro_batch = lambda *args, **kwargs: nullcontext()
    actor.offload_param_and_grad = lambda offload_grad=False: setattr(
        actor, "is_weight_offloaded", True
    )
    actor.load_param_and_grad = lambda device_id, load_grad=False: setattr(
        actor, "is_weight_offloaded", False
    )
    actor.load_optimizer = lambda device_id: setattr(
        actor, "is_optimizer_offloaded", False
    )
    actor.model_provider_func = lambda: _TinyDiffusionVelocityPolicy(scale=0.0)
    actor.get_model_state_dict = lambda cpu_offload=False, full_state_dict=True: {
        k: v.detach().clone() for k, v in actor.model.state_dict().items()
    }

    def _optimizer_step():
        norm = torch.nn.utils.clip_grad_norm_(actor.model.parameters(), 10.0)
        actor.optimizer.step()
        return norm.item(), [0.1]

    actor.optimizer_step = _optimizer_step
    actor.build_optimizer_step_metrics = lambda grad_norm, lr_list: {
        "actor/grad_norm": grad_norm,
        "actor/lr": lr_list[0],
    }

    ema = _RolloutEMA(actor.cfg.algorithm.nft_tau, use_fp32=False)
    ema.initialize(actor.get_model_state_dict(), ["scale"])
    actor._rollout_ema = ema

    assert actor.get_rollout_state_dict() is ema.state_dict
    actor.version = 1
    assert actor.get_rollout_state_dict() is not ema.state_dict
    actor.version = 0

    batch = {
        "prev_logprobs": torch.zeros(2, 1),
        "advantages": torch.tensor([[1.0], [0.0]]),
        "loss_mask": torch.ones(2, 1, dtype=torch.bool),
        "forward_inputs": {
            "cond": torch.ones(2, 4),
            "nft_x0": torch.ones(2, 4, 3),
            "nft_xcur": torch.full((2, 4, 3), 0.5),
            "nft_step_index": torch.tensor([1, 2]),
            "nft_noise_level": torch.zeros(2),
        },
    }
    actor.rollout_batches = [batch]
    actor._pool_env_names = [None]
    actor._order_training_batch = lambda: None

    before_scale = actor.model.scale.detach().clone()
    before_ema = ema.state_dict["scale"].detach().clone()
    metrics = inspect.unwrap(EmbodiedNFTFSDPPolicy.run_training)(actor)
    assert metrics["actor/nft_tau"] == pytest.approx(0.5)
    assert actor.model.calls
    assert all(call["executed_only"] is False for call in actor.model.calls)
    assert not torch.equal(actor.model.scale, before_scale)
    torch.testing.assert_close(
        ema.state_dict["scale"], 0.5 * before_ema + 0.5 * actor.model.scale.detach()
    )
    assert actor.rollout_batch is None
    assert actor.rollout_batches == []


def test_init_rollout_ema_handles_offloaded_weights_and_rollback(monkeypatch):
    from rlinf.workers.actor.embodied_fsdp_actor_worker import EmbodiedFSDPActor
    from rlinf.workers.actor.fsdp_nft_policy_worker import (
        EmbodiedNFTFSDPPolicy,
        _RolloutEMA,
    )

    events: list[str] = []

    def _base_load(self, device_id, load_grad: bool = False) -> None:
        self.is_weight_offloaded = False
        events.append("load")

    def _base_offload(self, offload_grad: bool = False) -> None:
        self.is_weight_offloaded = True
        events.append("offload")

    monkeypatch.setattr(EmbodiedFSDPActor, "load_param_and_grad", _base_load)
    monkeypatch.setattr(EmbodiedFSDPActor, "offload_param_and_grad", _base_offload)

    actor = object.__new__(EmbodiedNFTFSDPPolicy)
    actor.device = torch.device("cpu")
    actor.is_weight_offloaded = True
    actor.param_names_need_sync = ["w"]
    actor._rollout_ema = _RolloutEMA(0.5, use_fp32=False)

    def _get_state_dict(cpu_offload: bool, full_state_dict: bool):
        assert not actor.is_weight_offloaded
        events.append("get_state_dict")
        return {"w": torch.tensor([1.0, 2.0])}

    actor.get_model_state_dict = _get_state_dict

    actor._init_rollout_ema()
    assert events == ["load", "get_state_dict", "offload"]
    assert actor.is_weight_offloaded is True
    assert actor._rollout_ema.state_dict["w"].device.type == "cpu"

    # Exception during state dict gather still restores offloaded state.
    events.clear()

    def _failing_state_dict(cpu_offload: bool, full_state_dict: bool):
        assert not actor.is_weight_offloaded
        raise RuntimeError("gather failed")

    actor.get_model_state_dict = _failing_state_dict
    with pytest.raises(RuntimeError, match="gather failed"):
        actor._init_rollout_ema()
    assert events == ["load", "offload"]
    assert actor.is_weight_offloaded is True
