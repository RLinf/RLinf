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

"""Heterogeneous env modes, and the observations env workers send the policy."""

import json
import sys
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

import rlinf.workers.env.env_worker as env_worker_module
from rlinf.config import (
    resolve_env_mode_cfg,
    validate_embodied_cfg,
    validate_env_policy_fields,
    validate_env_training_cfg,
    validate_eval_env_cfg,
)
from rlinf.data.schema.embodied_types import PolicyInput
from rlinf.envs.layout import EnvLayout
from rlinf.envs.policy_obs import PolicyObsSpec
from rlinf.utils.metric_utils import compute_evaluate_metrics
from rlinf.workers.env.env_worker import EnvWorker


def _env(env_type: str, total_num_envs: int, **fields) -> dict:
    return {
        "env_type": env_type,
        "total_num_envs": total_num_envs,
        "rollout_epoch": 1,
        "max_steps_per_rollout_epoch": 80,
        "max_episode_steps": 80,
        "auto_reset": False,
        "ignore_terminations": False,
        "group_size": 1,
        "video_cfg": {"save_video": False},
        **fields,
    }


def _hetero_mode(**envs: dict):
    return OmegaConf.create({"envs": envs})


def test_homogeneous_mode_is_hosted_unchanged_by_every_worker():
    mode_cfg = OmegaConf.create(_env("libero", 8))
    layout = EnvLayout(mode_cfg, world_size=2, path="env.train")

    assignment = layout.assign(1)

    assert assignment.cfg is mode_cfg
    assert (assignment.name, assignment.rank, assignment.world_size) == (None, 1, 2)
    assert layout.mode_fields() == {}
    metrics = {"success_once": torch.ones(2)}
    assert assignment.scoped(metrics) == metrics


def test_listed_envs_get_contiguous_worker_blocks_sized_by_their_share():
    mode_cfg = _hetero_mode(libero=_env("libero", 48), maniskill=_env("maniskill", 16))
    layout = EnvLayout(mode_cfg, world_size=4, path="env.train")

    hosted = [(a.name, a.rank, a.world_size) for a in map(layout.assign, range(4))]

    assert hosted == [
        ("libero", 0, 3),
        ("libero", 1, 3),
        ("libero", 2, 3),
        ("maniskill", 0, 1),
    ]
    assert layout.assign(3).cfg is mode_cfg.envs.maniskill


@pytest.mark.parametrize(
    ("libero_fields", "agreed"),
    [
        ({}, {"max_steps_per_rollout_epoch": 80, "max_episode_steps": 80}),
        ({"max_episode_steps": 300, "max_steps_per_rollout_epoch": 320}, {}),
    ],
)
def test_heterogeneous_mode_carries_only_the_loop_fields_its_envs_agree_on(
    libero_fields, agreed
):
    mode_cfg = _hetero_mode(
        libero=_env("libero", 8, **libero_fields),
        maniskill=_env("maniskill", 8),
    )

    fields = EnvLayout(mode_cfg, world_size=2, path="env.train").mode_fields()

    assert fields == {
        "total_num_envs": 16,
        "rollout_epoch": 1,
        "auto_reset": False,
        "ignore_terminations": False,
        **agreed,
    }


@pytest.mark.parametrize(
    ("mode", "world_size", "match"),
    [
        # 64 envs on 2 workers is 32 per worker, which 48 LIBERO envs cannot fill.
        (
            {
                "envs": {
                    "libero": _env("libero", 48),
                    "maniskill": _env("maniskill", 16),
                }
            },
            2,
            r"libero.total_num_envs must be a multiple of 32",
        ),
        (
            {
                "max_steps_per_rollout_epoch": 80,
                "envs": {
                    "libero": _env("libero", 8),
                    "maniskill": _env("maniskill", 8, max_steps_per_rollout_epoch=40),
                },
            },
            2,
            r"env.train.max_steps_per_rollout_epoch is 80, but the envs under "
            r"env.train.envs set max_steps_per_rollout_epoch to",
        ),
        (
            {"video_cfg": {"save_video": False}, "envs": {"libero": _env("libero", 8)}},
            1,
            r"env.train.video_cfg would apply to none of them",
        ),
        (
            {
                "total_num_envs": 32,
                "envs": {
                    "libero": _env("libero", 8),
                    "maniskill": _env("maniskill", 8),
                },
            },
            2,
            r"env.train.total_num_envs is 32, but the envs under env.train.envs give 16",
        ),
        (
            {"envs": {"libero": {"total_num_envs": 8}}},
            1,
            r"env.train.envs.libero must be an env config with env_type",
        ),
        (
            {"envs": {"libero": _env("libero", 0)}},
            1,
            r"total_num_envs must be a positive int",
        ),
    ],
)
def test_layout_rejects_modes_its_workers_cannot_run(mode, world_size, match):
    with pytest.raises(ValueError, match=match):
        EnvLayout(OmegaConf.create(mode), world_size=world_size, path="env.train")


def test_each_env_reports_its_own_metrics_beside_the_overall_ones():
    layout = EnvLayout(
        _hetero_mode(libero=_env("libero", 4), maniskill=_env("maniskill", 2)),
        world_size=3,
        path="env.eval",
    )
    success_per_rank = [
        torch.tensor([1.0, 1.0]),
        torch.tensor([1.0, 0.0]),
        torch.tensor([0.0, 0.0]),
    ]

    metrics = compute_evaluate_metrics(
        [
            {
                "success_once": success,
                **layout.assign(rank).scoped({"success_once": success}),
            }
            for rank, success in enumerate(success_per_rank)
        ]
    )

    assert float(metrics["success_once"]) == pytest.approx(0.5)
    assert float(metrics["libero/success_once"]) == pytest.approx(0.75)
    assert float(metrics["maniskill/success_once"]) == pytest.approx(0.0)
    assert metrics["num_trajectories"] == 6


def test_env_worker_runs_its_env_on_the_workers_hosting_that_env(monkeypatch):
    created = []

    class Simulator:
        def __init__(self, cfg, num_envs, seed_offset, total_num_processes, **_):
            created.append((cfg.env_type, num_envs, seed_offset, total_num_processes))

    requested = []

    def get_env_cls(env_type, env_cfg):
        requested.append(env_type)
        return Simulator

    monkeypatch.setattr(env_worker_module, "get_env_cls", get_env_cls)
    mode_cfg = _hetero_mode(
        libero=_env("libero", 8),
        maniskill=_env(
            "maniskill", 8, override_cfgs=[{"scene": "first"}, {"scene": "second"}]
        ),
    )
    worker = object.__new__(EnvWorker)
    worker.cfg = OmegaConf.create({"env": {}})
    worker.stage_num = 2
    worker._worker_info = None
    worker.use_reward_model = False
    worker.use_realworld_reward = False
    # The last of 4 workers is the second of the 2 hosting ManiSkill.
    worker.train_assignment = EnvLayout(mode_cfg, 4, "env.train").assign(3)
    worker.eval_assignment = None

    worker.update_env_cfg()
    worker._setup_env_and_wrappers(
        worker.train_assignment, num_envs_per_stage=2, insert_delay=False
    )

    assert requested == ["maniskill"]
    assert created == [("maniskill", 2, 2, 4), ("maniskill", 2, 3, 4)]
    assert mode_cfg.envs.maniskill.override_cfg.scene == "second"


def test_config_gives_a_heterogeneous_mode_the_loop_fields_rollout_reads():
    mode_cfg = _hetero_mode(libero=_env("libero", 8), maniskill=_env("maniskill", 8))
    OmegaConf.set_struct(mode_cfg, True)

    resolve_env_mode_cfg(mode_cfg, "env.train", env_world_size=2)

    assert mode_cfg.total_num_envs == 16
    assert mode_cfg.max_steps_per_rollout_epoch == 80
    assert mode_cfg.max_episode_steps == 80
    assert mode_cfg.auto_reset is False


def test_spec_normalizes_masked_and_unmasked_trajectories_to_their_own_length():
    layout = EnvLayout(
        _hetero_mode(
            libero=_env(
                "libero", 4, max_episode_steps=300, max_steps_per_rollout_epoch=320
            ),
            maniskill=_env("maniskill", 4, ignore_terminations=True),
        ),
        world_size=2,
        path="env.train",
    )
    libero, maniskill = layout.spec_of_rank(0), layout.spec_of_rank(1)

    assert (libero.name, libero.ranks) == ("libero", range(0, 1))
    assert (libero.has_loss_mask, libero.reference_length) == (True, 300)
    assert (maniskill.has_loss_mask, maniskill.reference_length) == (False, 80)
    assert libero.chunk_steps(num_action_chunks=8) == 40
    assert layout.spec("maniskill") is maniskill


@pytest.mark.parametrize(
    ("env_weighting", "expected"),
    [
        # 4 LIBERO trajectories of 320 steps and 8 ManiSkill ones of 80 steps.
        ("trajectory", {"libero": 160.0, "maniskill": 160.0}),
        ("sample", {"libero": 320.0, "maniskill": 80.0}),
    ],
)
def test_env_weighting_picks_one_shared_or_one_own_length_per_env(
    env_weighting, expected
):
    layout = EnvLayout(
        _hetero_mode(
            libero=_env(
                "libero", 4, max_episode_steps=320, max_steps_per_rollout_epoch=320
            ),
            maniskill=_env("maniskill", 4, rollout_epoch=2),
        ),
        world_size=2,
        path="env.train",
    )

    assert layout.reference_lengths(env_weighting) == expected


def test_one_env_keeps_its_own_length_under_either_weighting():
    layout = EnvLayout(OmegaConf.create(_env("libero", 8)), world_size=2, path="p")

    assert layout.reference_lengths("trajectory") == {None: 80.0}
    assert layout.reference_lengths("sample") == {None: 80.0}
    with pytest.raises(ValueError, match="'trajectory' or 'sample', got 'episode'"):
        layout.reference_lengths("episode")


def test_each_env_sees_the_algorithm_with_its_own_group_size_and_overrides():
    layout = EnvLayout(
        _hetero_mode(
            libero=_env("libero", 8, group_size=8),
            maniskill=_env("maniskill", 8, group_size=4),
        ),
        world_size=2,
        path="env.train",
    )
    algorithm_cfg = OmegaConf.create(
        {
            "group_size": 2,
            "gamma": 1.0,
            "envs": {"maniskill": {"gamma": 0.99, "loss_weight": 2.0}},
        }
    )

    libero = layout.spec("libero").algorithm_cfg(algorithm_cfg)
    maniskill = layout.spec("maniskill").algorithm_cfg(algorithm_cfg)

    assert (libero.group_size, libero.gamma, libero.get("loss_weight")) == (
        8,
        1.0,
        None,
    )
    assert (maniskill.group_size, maniskill.gamma, maniskill.loss_weight) == (
        4,
        0.99,
        2.0,
    )
    assert "envs" not in maniskill


def _training_cfg(algorithm=None, runner=None, **envs):
    return OmegaConf.create(
        {
            "env": {"train": {"envs": envs}},
            "algorithm": {"loss_type": "actor_critic", **(algorithm or {})},
            "runner": runner or {},
        }
    )


@pytest.mark.parametrize(
    ("algorithm", "runner", "match"),
    [
        ({"envs": {"metaworld": {}}}, None, r"must name an env under env.train.envs"),
        (
            {"envs": {"libero": {"group_size": 4}}},
            None,
            r"may set \['loss_weight'.*got \['group_size'\]",
        ),
        ({"adv_norm_scope": "rank"}, None, r"must be 'env' or 'all', got 'rank'"),
        (
            {"adv_type": "grpo", "adv_norm_scope": "all"},
            None,
            r"adv_norm_scope='all' sets the scope .* got adv_type='grpo'",
        ),
        (
            {"adv_type": "gae", "adv_norm_scope": "all", "normalize_advantages": False},
            None,
            r"normalize_advantages=False",
        ),
        (
            {"adv_type": "raw", "adv_norm_scope": "all"},
            None,
            r"normalize_advantages=False",
        ),
        (
            {"adv_type": "gae_dynamic", "adv_norm_scope": "all"},
            None,
            r"got adv_type='gae_dynamic'",
        ),
        (
            {"adv_type": "grpo", "group_size": 8},
            None,
            r"so env.train.envs.libero needs group_size > 1, got 1",
        ),
        (
            {"loss_type": "embodied_nft"},
            None,
            r"heterogeneous NFT needs algorithm.env_weighting='sample'",
        ),
        (
            {"envs": {"libero": {"loss_weight": 0.0}}},
            None,
            r"Expected a positive loss_weight for env.train.envs.libero, got 0.0",
        ),
        (
            {"envs": {"maniskill": {"loss_weight": -0.5}}},
            None,
            r"Expected a positive loss_weight for env.train.envs.maniskill, got -0.5",
        ),
        ({}, {"use_training_pipeline": True}, r"runner.use_training_pipeline"),
    ],
)
def test_config_rejects_per_env_settings_the_run_cannot_honor(algorithm, runner, match):
    cfg = _training_cfg(
        algorithm, runner, libero=_env("libero", 8), maniskill=_env("maniskill", 8)
    )
    layout = EnvLayout(cfg.env.train, world_size=2, path="env.train")

    with pytest.raises(AssertionError, match=match):
        validate_env_training_cfg(cfg, layout, stage_num=1, actor_world_size=2)


@pytest.mark.parametrize(("maniskill_steps", "accepted"), [(80, True), (84, False)])
def test_config_checks_the_horizon_of_each_eval_env(maniskill_steps, accepted):
    # The envs' horizons differ, so env.eval itself carries none.
    cfg = OmegaConf.create(
        {
            "env": {
                "eval": {
                    "envs": {
                        "libero": _env("libero", 8, max_steps_per_rollout_epoch=320),
                        "maniskill": _env(
                            "maniskill", 8, max_steps_per_rollout_epoch=maniskill_steps
                        ),
                    }
                }
            }
        }
    )

    if accepted:
        assert validate_eval_env_cfg(cfg, 2, 1, num_action_chunks=8) == 8
        return
    with pytest.raises(
        AssertionError, match=r"env.eval.envs.maniskill.max_steps_per_rollout_epoch"
    ):
        validate_eval_env_cfg(cfg, 2, 1, num_action_chunks=8)


def test_config_keeps_reward_models_to_one_env_configuration():
    cfg = _training_cfg(libero=_env("libero", 8), maniskill=_env("maniskill", 8))
    cfg.reward = {"use_reward_model": True}
    layout = EnvLayout(cfg.env.train, world_size=2, path="env.train")

    with pytest.raises(AssertionError, match=r"reward.use_reward_model"):
        validate_env_training_cfg(cfg, layout, stage_num=1, actor_world_size=2)


def test_config_runs_listed_envs_only_on_the_hf_rollout_backend():
    # The SGLang eval worker reads one loop per mode, as on a homogeneous run.
    cfg = OmegaConf.create(
        {
            "runner": {"only_eval": False, "task_type": "embodied"},
            "actor": {"model": {"model_type": "openvla_oft"}},
            "rollout": {"rollout_backend": "sglang"},
            "algorithm": {},
            "env": {
                "eval": {
                    "envs": {
                        "libero": _env("libero", 8),
                        "maniskill": _env("maniskill", 8),
                    }
                }
            },
        }
    )

    with pytest.raises(
        AssertionError, match=r"only rollout_backend='huggingface' runs listed envs"
    ):
        validate_embodied_cfg(cfg)


def test_config_needs_each_env_split_evenly_across_actors_in_whole_groups():
    # One worker of 8 ManiSkill envs feeds 4 actors 2 envs each, which splits
    # its groups of 4.
    cfg = _training_cfg(
        libero=_env("libero", 8), maniskill=_env("maniskill", 8, group_size=4)
    )
    layout = EnvLayout(cfg.env.train, world_size=2, path="env.train")

    validate_env_training_cfg(cfg, layout, stage_num=1, actor_world_size=2)
    with pytest.raises(AssertionError, match=r"4 shards of whole groups of 4"):
        validate_env_training_cfg(cfg, layout, stage_num=1, actor_world_size=4)


@pytest.mark.parametrize(
    ("model_type", "accepted"), [("openvla_oft", True), ("openpi", False)]
)
def test_config_gives_per_env_action_statistics_only_to_a_policy_that_reads_them(
    model_type, accepted
):
    cfg = OmegaConf.create(
        {
            "env": {
                "train": {
                    "envs": {
                        "libero": _env("libero", 8),
                        "maniskill": _env("maniskill", 8, unnorm_key="bridge_orig"),
                    }
                }
            }
        }
    )
    model_cfg = OmegaConf.create({"model_type": model_type})

    if accepted:
        validate_env_policy_fields(cfg, model_cfg)
        return
    with pytest.raises(
        AssertionError,
        match=r"maniskill.unnorm_key is read by model_type \['openvla_oft'\], "
        r"got 'openpi'",
    ):
        validate_env_policy_fields(cfg, model_cfg)


def test_config_keeps_smooth_intervention_to_a_homogeneous_mode():
    mode_cfg = _hetero_mode(
        real=_env("real", 1, smooth_intervene=True), maniskill=_env("maniskill", 1)
    )

    with pytest.raises(
        AssertionError, match="real.smooth_intervene requires a homogeneous"
    ):
        resolve_env_mode_cfg(mode_cfg, "env.train", env_world_size=2)


def test_policy_obs_spec_leaves_observations_alone_when_unset():
    obs = {"main_images": torch.zeros(1, 4, 4, 3, dtype=torch.uint8)}

    spec = PolicyObsSpec.from_cfg(OmegaConf.create(_env("libero", 1)))

    assert spec.apply(obs) is obs


def test_observations_of_different_simulators_conform_to_one_policy_batch():
    # LIBERO sends a 256x256 main and wrist view; this ManiSkill scene sends
    # one 480x640 view and a differently sized state.
    libero_obs = {
        "main_images": torch.randint(0, 256, (2, 256, 256, 3), dtype=torch.uint8),
        "wrist_images": torch.randint(0, 256, (2, 256, 256, 3), dtype=torch.uint8),
        "extra_view_images": None,
        "states": torch.zeros(2, 8),
        "task_descriptions": ["open the drawer", "open the drawer"],
    }
    maniskill_obs = {
        "main_images": torch.randint(0, 256, (1, 480, 640, 3), dtype=torch.uint8),
        "wrist_images": None,
        "extra_view_images": None,
        "states": torch.zeros(1, 7),
        "task_descriptions": ["put the carrot on the plate"],
    }
    spec = PolicyObsSpec.from_cfg(
        OmegaConf.create(
            {
                "policy_obs": {
                    "keys": ["main_images", "task_descriptions"],
                    "image_size": [224, 224],
                }
            }
        )
    )

    batch = PolicyInput.merge(
        [
            PolicyInput(obs=spec.apply(libero_obs)),
            PolicyInput(obs=spec.apply(maniskill_obs)),
        ]
    )

    assert batch.obs["main_images"].shape == (3, 224, 224, 3)
    assert batch.obs["main_images"].dtype == torch.uint8
    assert batch.obs["wrist_images"] is None
    assert batch.obs["states"] is None
    assert batch.obs["task_descriptions"] == [
        "open the drawer",
        "open the drawer",
        "put the carrot on the plate",
    ]
    assert libero_obs["wrist_images"] is not None


def test_policy_obs_spec_resizes_stacked_views_and_keeps_pixel_values():
    spec = PolicyObsSpec(image_size=[2, 2])
    obs = {
        "wrist_images": np.full((1, 3, 4, 4, 3), 200, dtype=np.uint8),
        "states": torch.ones(1, 7),
    }

    conformed = spec.apply(obs)

    assert conformed["wrist_images"].shape == (1, 3, 2, 2, 3)
    assert torch.equal(
        conformed["wrist_images"], torch.full((1, 3, 2, 2, 3), 200, dtype=torch.uint8)
    )
    assert conformed["states"] is obs["states"]


def test_policy_obs_spec_passes_control_entries_through_and_conforms_history():
    active_mask = torch.tensor([True, False])
    frame_mask = torch.ones(2, 3, dtype=torch.bool)
    history = {
        "main_images": torch.zeros(2, 3, 4, 4, 3, dtype=torch.uint8),
        "wrist_images": torch.zeros(2, 3, 4, 4, 3, dtype=torch.uint8),
        "frame_mask": frame_mask,
    }
    obs = {
        "main_images": torch.zeros(2, 4, 4, 3, dtype=torch.uint8),
        "states": torch.zeros(2, 8),
        "active_mask": active_mask,
        "history": history,
    }

    conformed = PolicyObsSpec(keys=["main_images"], image_size=[2, 2]).apply(obs)

    assert conformed["states"] is None
    assert conformed["active_mask"] is active_mask
    assert conformed["history"]["main_images"].shape == (2, 3, 2, 2, 3)
    assert conformed["history"]["wrist_images"] is None
    assert conformed["history"]["frame_mask"] is frame_mask
    assert history["main_images"].shape == (2, 3, 4, 4, 3)


@pytest.mark.parametrize("only_eval", [True, False])
def test_psi0_validation_checks_each_listed_env(only_eval):
    from rlinf.config import _validate_psi0_eval_cfg, _validate_psi0_train_cfg

    mode = "eval" if only_eval else "train"
    cfg = OmegaConf.create(
        {
            "runner": {
                "only_eval": only_eval,
                "val_check_interval": -1,
                "rtc": {"enabled": False},
                "enable_decoupled_mode": False,
            },
            "rollout": {
                "rollout_backend": "huggingface",
                "collect_prev_infos": not only_eval,
                "recompute_logprobs": False,
            },
            "actor": {
                "model": {
                    "num_action_chunks": 24,
                    "action_dim": 36,
                    "add_value_head": True,
                    "psi0": {
                        "plan_horizon": 30,
                        "overlap_horizon": 6,
                        "sampler": (
                            "deterministic_euler"
                            if only_eval
                            else "stochastic_transition"
                        ),
                        "rtc": {"enabled": True},
                    },
                },
                "fsdp_config": {"use_orig_params": True},
            },
            "algorithm": {"adv_type": "gae", "loss_type": "actor_critic"},
            "critic": {"use_critic_model": False},
            "env": {
                mode: {
                    "envs": {
                        "a": {"env_type": "simple", "total_num_envs": 1},
                        "b": {"env_type": "simple", "total_num_envs": 1},
                    }
                }
            },
        }
    )
    OmegaConf.set_struct(cfg, True)
    validator = _validate_psi0_eval_cfg if only_eval else _validate_psi0_train_cfg

    validator(cfg, cfg.actor.model, only_eval)

    cfg.env[mode].envs.b.env_type = "libero"
    with pytest.raises(AssertionError, match=r"env_type='simple'"):
        validator(cfg, cfg.actor.model, only_eval)


def test_policy_obs_spec_rejects_keys_the_policy_batch_does_not_carry():
    with pytest.raises(ValueError, match=r"unknown keys \['main_image'\]"):
        PolicyObsSpec(keys=["main_image"])


def test_policy_obs_spec_aligns_missing_camera_keys_across_eval_obs():
    from rlinf.data.schema.embodied_types import batch_format

    spec = PolicyObsSpec(keys=["main_images", "task_descriptions"], image_size=[8, 8])
    libero_obs = {
        "main_images": torch.zeros(2, 16, 16, 3),
        "wrist_images": torch.zeros(2, 16, 16, 3),
        "states": torch.zeros(2, 7),
        "task_descriptions": ["pick", "place"],
    }
    maniskill_obs = {
        "main_images": torch.zeros(2, 12, 20, 3),
        "states": torch.zeros(2, 8),
        "task_descriptions": ["put", "stack"],
    }
    assert batch_format(spec.apply(libero_obs)) == batch_format(
        spec.apply(maniskill_obs)
    )


def test_validate_eval_env_cfg_defaults_missing_group_size():
    eval_cfg = _env("d4rl", 4)
    eval_cfg.pop("group_size")
    cfg = OmegaConf.create({"env": {"eval": eval_cfg}})
    OmegaConf.set_struct(cfg, True)
    assert (
        validate_eval_env_cfg(cfg, env_world_size=2, stage_num=1, num_action_chunks=8)
        == 2
    )


def test_config_needs_grpo_envs_to_stop_trajectories_at_their_first_done():
    cfg = _training_cfg(
        {"adv_type": "grpo"},
        libero=_env("libero", 8, group_size=2),
        maniskill=_env("maniskill", 8, group_size=2, ignore_terminations=True),
    )
    layout = EnvLayout(cfg.env.train, world_size=2, path="env.train")

    with pytest.raises(AssertionError, match=r"env.train.envs.maniskill needs"):
        validate_env_training_cfg(cfg, layout, stage_num=1, actor_world_size=2)


@pytest.mark.parametrize("batched", [False, True], ids=["3.7.2", "3.9.4"])
def test_behavior_stage_routes_only_selected_actions(batched):
    from rlinf.envs.sim.behavior.behavior_env import BehaviorProcess

    cls = BehaviorProcess.__ray_metadata__.modified_class
    worker = cls.__new__(cls)
    worker.env = mock.Mock()
    worker.batched = batched
    worker.use_legacy_proprio = False
    worker.skip_intermediate_renders = True
    worker.step_supports_get_obs = True
    worker.step_supports_render = True
    worker.step_supports_env_indices = True
    worker.env.step.return_value = (["obs"], [1.0], [False], [False], [{}])
    actions = torch.arange(4).reshape(2, 2, 1)

    obs, rewards, *_ = worker.chunk_step(actions, [1])
    assert obs == (None, ["obs"])
    assert [reward.tolist() for reward in rewards] == [[1.0], [1.0]]
    for timestep, call in enumerate(worker.env.step.call_args_list):
        active_actions = call.args[0]
        assert isinstance(active_actions, torch.Tensor if batched else list)
        assert active_actions[0].tolist() == [2 + timestep]
        assert call.kwargs == {
            "env_indices": [1],
            "get_obs": timestep == 1,
            "render": timestep == 1,
        }


def test_behavior_2026_resets_missing_pose_to_selected_scene_template(
    monkeypatch, tmp_path
):
    from rlinf.envs.sim.behavior import instance_loader as il

    monkeypatch.setitem(
        sys.modules,
        "omnigibson.utils.python_utils",
        SimpleNamespace(recursively_convert_to_torch=lambda value: value),
    )
    monkeypatch.setitem(
        sys.modules,
        "omnigibson.tasks.behavior_task",
        SimpleNamespace(
            get_presampled_robot_poses=lambda poses, model, key: poses[model]
        ),
    )
    settle = mock.Mock()
    monkeypatch.setattr(il, "_settle_instance_scenes", settle)
    pose = {"position": [1, 2, 3], "orientation": [0, 0, 0, 1]}
    path = tmp_path / "instance.json"
    instance = il.ActivityInstanceFile(301, str(path), "tro_state")
    loader = il.BatchedActivityInstanceLoader(
        {}, "turning_on_radio", 301, "disabled", (instance,)
    )
    scenes = [mock.Mock(), mock.Mock()]
    robots = [mock.Mock(), mock.Mock(model="R1Pro", n_joints=0)]
    template = ([4, 5, 0], [0, 0, 1, 0])
    robots[1].get_position_orientation.side_effect = [template]
    task = mock.Mock(object_scopes=[{}, {}])
    task.get_agent.side_effect = lambda env, idx: robots[idx]
    env = SimpleNamespace(scenes=scenes, task=task, num_envs=2)

    for state in ({"robot_poses": {"R1Pro": [pose]}}, {}, {}):
        path.write_text(json.dumps(state))
        loader.prepare_reset(env, [1])
    assert robots[1].set_position_orientation.call_args_list == [
        mock.call(pose["position"], pose["orientation"], frame="scene"),
        mock.call(*template, frame="scene"),
        mock.call(*template, frame="scene"),
    ]
    robots[0].reset.assert_not_called()
    scenes[0].write_task_metadata.assert_not_called()
    scenes[1].write_task_metadata.assert_called_with(key="robot_poses", data=None)
    assert settle.call_args_list == [mock.call(env, [1])] * 3


@pytest.mark.parametrize("legacy_type", [None, "behavior", "behavior2025"])
@pytest.mark.parametrize(
    "episode,budget,expected",
    [(None, None, (3226, 3232)), (33, None, (33, 64)), (65, 32, (65, 32))],
)
def test_behavior_step_limits_are_resolved_by_eval_config_validation(
    monkeypatch, tmp_path, legacy_type, episode, budget, expected
):
    metadata = tmp_path / "2026-challenge-task-instances/metadata"
    metadata.mkdir(parents=True)
    (metadata / "task.jsonl").write_text(
        json.dumps({"task_name": "turning_on_radio", "length": 2150}) + "\n"
    )
    monkeypatch.setenv("OMNIGIBSON_DATA_PATH", str(tmp_path))
    behavior = _env(
        "behavior2026",
        4,
        max_episode_steps=episode,
        max_steps_per_rollout_epoch=budget,
        omni_config={"task": {"activity_name": "turning_on_radio"}},
    )
    mode = behavior
    if legacy_type:
        # Legacy rollout budgets can span episodes without the 2026 chunk cap.
        legacy = _env(
            legacy_type, 4, max_episode_steps=33, max_steps_per_rollout_epoch=4096
        )
        mode = {"envs": {"behavior": behavior, "legacy": legacy}}
    cfg = OmegaConf.create({"env": {"eval": mode}})
    OmegaConf.set_struct(cfg, True)

    validate_eval_env_cfg(cfg, env_world_size=2, stage_num=1, num_action_chunks=32)

    configs = EnvLayout.env_cfgs(cfg.env.eval, "env.eval")
    behavior_cfg = configs["env.eval.envs.behavior" if legacy_type else "env.eval"]
    assert (
        behavior_cfg.max_episode_steps,
        behavior_cfg.max_steps_per_rollout_epoch,
    ) == expected
    if legacy_type:
        assert cfg.env.eval.envs.legacy.max_episode_steps == 33
        assert cfg.env.eval.envs.legacy.max_steps_per_rollout_epoch == 4096


@pytest.fixture
def behavior_sharded_slice(monkeypatch):
    from rlinf.envs.sim.behavior import behavior_env as be

    monkeypatch.setattr(be.ray, "get", lambda result: result)
    monkeypatch.setattr(be.BehaviorEnv, "device", property(lambda _: "cpu"))
    actor_cls = be.BehaviorProcess.__ray_metadata__.modified_class
    actors = [actor_cls.__new__(actor_cls) for _ in range(2)]
    env = be.BehaviorEnv.__new__(be.BehaviorEnv)
    env.pool = be.BehaviorProcessPool.__new__(be.BehaviorProcessPool)
    env.pool.num_env_subprocess = 2
    env.pool.env_processes = [
        SimpleNamespace(
            reset=SimpleNamespace(remote=actor.reset),
            get_scene_state=SimpleNamespace(remote=actor.get_scene_state),
        )
        for actor in actors
    ]
    env.batched = True
    env.pool_offset, env.num_envs = 1, 2  # shard 1 row 0, then shard 0 row 1
    env.task_description = "Turn on the radio."
    for actor in actors:
        actor.batched = True
        actor.use_legacy_proprio = False
    return env, actors


def test_behavior_final_chunk_only_sends_remaining_actions(behavior_sharded_slice):
    env, _ = behavior_sharded_slice
    env.cfg = SimpleNamespace(max_episode_steps=33)
    env.max_episode_steps = torch.tensor(env.cfg.max_episode_steps)
    env._fixed_eval = True
    env._steps_since_reset = 0
    env.ignore_terminations = env.auto_reset = False
    env.reward_coef = 1.0
    env._init_metrics()
    sent_steps = []

    def step_simulator(actions):
        count = actions.shape[1]
        sent_steps.append(count)
        reward = torch.zeros(env.num_envs)
        done = torch.zeros(env.num_envs, dtype=torch.bool)
        step = (None, reward, done, done, [{} for _ in range(env.num_envs)])
        return tuple([field] * count for field in step)

    env.env_chunk_step = step_simulator
    actions = torch.zeros(env.num_envs, 32, 23)
    env.chunk_step(actions)
    env.chunk_step(actions)
    assert sent_steps == [32, 1]


@pytest.mark.parametrize("batched", [False, True])
def test_behavior_reset_selects_named_instances_and_clears_metrics(
    behavior_sharded_slice, batched
):
    from rlinf.envs.sim.behavior import instance_loader as il

    env, actors = behavior_sharded_slice
    files = tuple(il.ActivityInstanceFile(i, str(i), "tro_state") for i in (301, 304))
    loader = il.BatchedActivityInstanceLoader if batched else il.ActivityInstanceLoader
    env.batched = batched
    for actor in actors:
        actor.batched = batched
        actor.instance_loader = loader({}, "radio", 301, "disabled", files)
        actor.instance_loader._load_tro_state_instances = mock.Mock()
        actor.env = SimpleNamespace(
            num_envs=2,
            reset=mock.Mock(
                return_value=([{}], {"obs_info": [{}]} if batched else [{}])
            ),
        )
    env.enable_offload = env.ignore_terminations = False
    env.record_metrics = True
    env.max_episode_steps = torch.tensor(33)
    env._init_metrics()
    env.success_once[:] = True
    env.returns[:] = 1
    env._wrap_obs = lambda obs: obs

    with pytest.raises(ValueError):
        env.reset(instance_ids=[301])
    _, info = env.reset(instance_ids=[301, 304])

    assert info["episode"]["success_once"].tolist() == [False, False]
    assert info["episode"]["return"].tolist() == [0, 0]
    for actor, idx, file in zip(actors, (1, 0), reversed(files), strict=True):
        actor.instance_loader._load_tro_state_instances.assert_called_once_with(
            actor.env, [file], [idx]
        )
        actor.env.reset.assert_called_once_with(get_obs=True, env_indices=[idx])


def test_behavior_scene_query_returns_only_selected_row(
    behavior_sharded_slice, monkeypatch
):
    env, actors = behavior_sharded_slice
    actor = actors[0]  # public index 1 maps to this actor's local row 1
    types = SimpleNamespace(AABB=object(), Open=object(), ToggledOn=object())
    monkeypatch.setitem(sys.modules, "omnigibson.object_states", types)
    monkeypatch.setitem(
        sys.modules,
        "omnigibson.utils.transform_utils",
        SimpleNamespace(
            relative_pose_transform=lambda pos, quat, origin, _: (pos - origin, quat),
        ),
    )
    quat = torch.tensor([0.0, 0.0, 0.0, 1.0])
    base, center = torch.tensor([1.0, 2.0, 0.0]), torch.tensor([2.0, 2.0, 0.5])
    robot = SimpleNamespace(name="agent", get_position_orientation=lambda: (base, quat))
    marker = SimpleNamespace(get_position_orientation=lambda: (center, quat))
    switch = SimpleNamespace(get_value=lambda: True, marker=marker)
    radio = SimpleNamespace(
        name="radio_1",
        category="radio",
        fixed_base=False,
        links={},
        get_position_orientation=marker.get_position_orientation,
        get_base_aligned_bbox=lambda: (center, quat, torch.ones(3), None),
        states={
            types.ToggledOn: switch,
            types.AABB: SimpleNamespace(get_value=lambda: (center - 1, center + 1)),
        },
    )
    cameras = ("zed_link", "left_realsense_link", "right_realsense_link")
    sensors = {
        f"{cam}:Camera:0": {"rgb": torch.full((2, 2, 3), i, dtype=torch.uint8)}
        for i, cam in enumerate(cameras)
    }
    raw = {robot.name: {**sensors, "proprio": torch.arange(61)}}
    actor.env = SimpleNamespace(
        task=SimpleNamespace(
            get_agent=lambda sim, idx: robot,
            object_scopes=[{}, {"radio": radio}],
            object_instance_to_category={"radio": "radio", "missing": "radio"},
        ),
        scenes=[None, SimpleNamespace(objects=[robot, radio])],
        episode_steps=[7, 42],
        get_obs=mock.Mock(return_value=([raw], {})),
    )
    obs, scene = env.get_scene_state(1)

    actor.env.get_obs.assert_called_once_with(env_indices=[1])
    assert obs["task_descriptions"] == [env.task_description]
    torch.testing.assert_close(obs["states"], torch.arange(61)[None])
    assert obs["main_images"][0, 0, 0, 0].item() == 0
    assert obs["wrist_images"][0, :, 0, 0, 0].tolist() == [1, 2]
    assert scene["scene_step"] == 42
    assert scene["base_pose_world"] == [*base.tolist(), *quat.tolist()]
    assert {k["task_key"]: k["status"] for k in scene["task_objects"]} == {
        "radio": "bound",
        "missing": "unbound",
    }
    record = scene["objects"]["radio_1"]
    assert record["pose"] == [1.0, 0.0, 0.5, *quat.tolist()]
    assert (
        record["toggled_on"]
        and record["parts"]["toggle_marker"]["pose"] == record["pose"]
    )
    assert record["obb_world"]["center"] == center.tolist()
    assert record["aabb_world"]["min"] == (center - 1).tolist()


def test_behavior_fixed_eval_stops_at_the_episode_limit(behavior_sharded_slice):
    env, _ = behavior_sharded_slice
    env._fixed_eval, env._steps_since_reset = True, 32
    env.cfg = SimpleNamespace(max_episode_steps=33)
    env.max_episode_steps = torch.tensor(33)
    env.auto_reset = env.ignore_terminations = False
    env.reward_coef = 1.0
    env._init_metrics()
    # The two simulator rows time out on the only remaining action.
    timeouts = torch.ones(env.num_envs, dtype=torch.bool)
    env.pool.env_chunk_step_slice = mock.Mock(
        return_value=([None], [torch.zeros(2)], [~timeouts], [timeouts], [[{}, {}]])
    )
    chunk = torch.arange(64).reshape(2, 32, 1)
    _, _, terminated, truncated, _ = env.chunk_step(chunk)

    stepped = env.pool.env_chunk_step_slice.call_args.args[-1]
    torch.testing.assert_close(stepped, chunk[:, :1])
    assert not terminated.any() and truncated.all()
    with pytest.raises(RuntimeError, match="Reset"):
        env.chunk_step(chunk)
    assert env.pool.env_chunk_step_slice.call_count == 1
