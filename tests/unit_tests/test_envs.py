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


def test_robodojo_group_cohort_pool_barrier_early_exit_and_retry():
    import asyncio

    import numpy as np

    from rlinf.agents.embodied.robodojo_cohort_pool import RoboDojoGroupCohortPool

    zero_action = {
        "left_arm": {
            "x": 0.0,
            "y": 0.0,
            "z": 0.0,
            "roll": 0.0,
            "pitch": 0.0,
            "yaw": 0.0,
        },
        "right_arm": {
            "x": 0.0,
            "y": 0.0,
            "z": 0.0,
            "roll": 0.0,
            "pitch": 0.0,
            "yaw": 0.0,
        },
        "left_gripper": {"width": 0.0},
        "right_gripper": {"width": 0.0},
    }
    img = np.zeros((4, 4, 3), dtype=np.uint8)
    created = []

    class FakeCohortActor:
        def __init__(self, idx, num_envs):
            self.idx = idx
            self.num_envs = num_envs
            self.fail_next_reset = idx == 0
            self.reset_calls = []
            self.step_calls = []
            self.closed = False

        def reset_macro(self, seeds):
            self.reset_calls.append(list(seeds))
            if self.fail_next_reset:
                self.fail_next_reset = False
                raise RuntimeError("UnStableError: cohort drifted")
            return [
                {
                    "state": zero_action,
                    "images": [img, img, img],
                    "instruction": f"put bottles (seed {seeds[i]})",
                    "done": False,
                    "reward": 0.0,
                    "success": False,
                    "outcome": None,
                    "native_steps": 0,
                    "timing": {"reset_s": 0.1, "render_s": 0.02},
                }
                for i in range(self.num_envs)
            ]

        def step_macro(self, actions):
            self.step_calls.append([a is not None for a in actions])
            return [
                {
                    "state": zero_action,
                    "images": None
                    if (i == 0 or actions[i] is None)
                    else [img, img, img],
                    "instruction": "put bottles",
                    "done": i == 0 or actions[i] is None,
                    "reward": 1.0 if i == 0 and actions[i] is not None else 0.0,
                    "success": i == 0 and actions[i] is not None,
                    "outcome": "done"
                    if i == 0
                    else ("skipped" if actions[i] is None else "reached"),
                    "native_steps": 0 if actions[i] is None else 5,
                    "timing": {
                        "ik_s": 0.01,
                        "physx_s": 0.05,
                        "state_s": 0.005,
                        "render_s": 0.02,
                        "control_steps": 5,
                    },
                }
                for i in range(self.num_envs)
            ]

        def close(self, clear_cache=False):
            del clear_cache
            self.closed = True

    def factory(task_name, gpu_id, cohort_size, cfg):
        del task_name, gpu_id, cfg
        actor = FakeCohortActor(len(created), cohort_size)
        created.append(actor)
        return actor

    async def _run():
        pool = RoboDojoGroupCohortPool(
            tasks=["put_bottles_into_dustbin"],
            gpu_ids=[0],
            cohorts_per_gpu=2,
            cohort_size=4,
            actor_factory=factory,
        )
        await pool.start()
        assert len(created) == 2

        async def _run_group(group_id: int, early_exit_slot: int | None):
            async def _traj(slot: int):
                sid = f"g{group_id}_s{slot}"
                spec = {
                    "embodiment": "robodojo",
                    "task_name": "put_bottles_into_dustbin",
                    "group_id": group_id,
                    "group_size": 4,
                    "layout_id": group_id * 10 + slot,
                }
                init_obs = await pool.open_session(sid, spec)
                assert len(init_obs["image_data"]) == 3
                try:
                    if early_exit_slot == slot:
                        # Simulates InvalidAction / token budget exit before execute().
                        await asyncio.sleep(0.01)
                        return "early_exit"
                    res = await pool.step_session(sid, zero_action)
                    return res["outcome"]
                finally:
                    await pool.close_session(sid)

            return await asyncio.gather(*(_traj(s) for s in range(4)))

        # Run Group 0 (with unstable retry + slot 2 early exit) and Group 1 concurrently.
        g0, g1 = await asyncio.gather(
            _run_group(0, early_exit_slot=2), _run_group(1, None)
        )
        assert g0 == ["done", "reached", "early_exit", "reached"]
        assert g1 == ["done", "reached", "reached", "reached"]

        # Pool released both cohorts; Group 2 reuses a cohort immediately.
        g2 = await _run_group(2, None)
        assert g2 == ["done", "reached", "reached", "reached"]

        stats = pool.get_stats()
        assert stats["completed_groups"] == 3
        assert stats["completed_steps"] == 3
        assert stats["unstable_retries"] == 1
        # Group 0's step ran with slot 2 masked as None (zero deadlock).
        assert any(
            call == [True, True, False, True]
            for call in created[0].step_calls + created[1].step_calls
        )

        pool.stop()
        assert all(a.closed for a in created)

    asyncio.run(_run())


def test_robodojo_embodied_dataset_prompt_and_tool_worker_contract():
    import asyncio

    import numpy as np

    from rlinf.agents.embodied.env_tool_worker import EmbodiedEnvToolWorker
    from rlinf.agents.embodied.protocol import ROBODOJO_SCHEMA, system_prompt
    from rlinf.agents.embodied.robodojo_cohort_pool import RoboDojoGroupCohortPool
    from rlinf.agents.embodied.task_dataset import EmbodiedTaskDataset
    from rlinf.agents.tool_call.schema import ToolChannelRequest

    ds = EmbodiedTaskDataset(
        task_suite_name="put_bottles_into_dustbin,organize_table",
        embodiment="robodojo",
        num_layouts_per_task=3,
    )
    assert len(ds) == 6
    assert ds[0].meta["task_name"] == "put_bottles_into_dustbin"
    assert ds[3].meta["task_name"] == "organize_table"
    assert ds[3].meta["layout_id"] == 0

    prompt = system_prompt("put bottles into dustbin", ROBODOJO_SCHEMA)
    assert "roll -1.57, pitch 0, yaw 1.57" in prompt
    assert "+x points forward" in prompt

    zero_action = {
        "left_arm": {
            "x": 0.0,
            "y": 0.0,
            "z": 0.0,
            "roll": 0.0,
            "pitch": 0.0,
            "yaw": 0.0,
        },
        "right_arm": {
            "x": 0.0,
            "y": 0.0,
            "z": 0.0,
            "roll": 0.0,
            "pitch": 0.0,
            "yaw": 0.0,
        },
        "left_gripper": {"width": 0.0},
        "right_gripper": {"width": 0.0},
    }
    img = np.zeros((4, 4, 3), dtype=np.uint8)

    class TinyActor:
        def reset_macro(self, seeds):
            return [
                {
                    "state": zero_action,
                    "images": [img, img, img],
                    "instruction": "put bottles",
                    "done": False,
                    "reward": 0.0,
                    "success": False,
                    "outcome": None,
                    "native_steps": 0,
                }
                for _ in seeds
            ]

        def step_macro(self, actions):
            return [
                {
                    "state": zero_action,
                    "images": None,
                    "instruction": "put bottles",
                    "done": True,
                    "reward": 1.0,
                    "success": True,
                    "outcome": "done",
                    "native_steps": 3,
                }
                for _ in actions
            ]

        def close(self, clear_cache=False):
            del clear_cache

    async def _run():
        cfg = OmegaConf.create(
            {
                "algorithm": {"group_size": 2},
                "data": {"task_suite_name": "put_bottles_into_dustbin"},
                "tools": {"embodied_env": {"max_concurrent_envs": 4}},
            }
        )
        worker = EmbodiedEnvToolWorker.__new__(EmbodiedEnvToolWorker)
        worker.cfg = cfg
        worker._backend_factory = None
        worker._robodojo_cfg = None
        worker._robodojo_pool = RoboDojoGroupCohortPool(
            tasks=["put_bottles_into_dustbin"],
            gpu_ids=[0],
            cohorts_per_gpu=1,
            cohort_size=2,
            actor_factory=lambda *args: TinyActor(),
        )
        await worker._robodojo_pool.start()
        worker._robodojo_pool_lock = asyncio.Lock()
        worker._robodojo_sessions = set()
        worker._sessions = {}
        worker._semaphore = asyncio.Semaphore(4)
        worker._worker_route_key = "worker-0"

        async def _drive(slot: int):
            sid = f"s_{slot}"
            r0 = await worker.handle_request(
                ToolChannelRequest(
                    session_id=sid,
                    request_type="session_start",
                    tool_args={
                        "embodiment": "robodojo",
                        "task_name": "put_bottles_into_dustbin",
                        "group_id": 7,
                        "group_size": 2,
                        "layout_id": slot,
                    },
                )
            )
            assert r0.success and r0.result["worker_route_key"] == "worker-0"
            r1 = await worker.handle_request(
                ToolChannelRequest(
                    session_id=sid,
                    request_type="execute",
                    tool_name="embodied_env",
                    tool_args={"action": zero_action},
                )
            )
            assert (
                r1.success and r1.result["done"] is True and r1.result["reward"] == 1.0
            )
            r2 = await worker.handle_request(
                ToolChannelRequest(session_id=sid, request_type="session_end")
            )
            assert r2.success

        await asyncio.gather(_drive(0), _drive(1))
        assert worker._robodojo_pool.get_stats()["completed_groups"] == 1
        worker._robodojo_pool.stop()

        # Verify eager_reset is disabled for deterministic layouts and active for random=True.
        det_pool = RoboDojoGroupCohortPool(
            tasks=["put_bottles_into_dustbin"],
            gpu_ids=[0],
            cohorts_per_gpu=1,
            cohort_size=2,
            task_config={"random": False},
            eager_reset=True,
            actor_factory=lambda *args: TinyActor(),
        )
        assert det_pool.eager_reset is False

        rand_pool = RoboDojoGroupCohortPool(
            tasks=["put_bottles_into_dustbin"],
            gpu_ids=[0],
            cohorts_per_gpu=1,
            cohort_size=2,
            task_config={"random": True},
            eager_reset=True,
            actor_factory=lambda *args: TinyActor(),
        )
        assert rand_pool.eager_reset is True
        await rand_pool.start()
        for gid in (10, 11):

            async def _one(slot: int, group_id: int = gid):
                sid = f"er_g{group_id}_s{slot}"
                obs = await rand_pool.open_session(
                    sid,
                    {
                        "task_name": "put_bottles_into_dustbin",
                        "group_id": group_id,
                        "group_size": 2,
                        "layout_id": slot,
                    },
                )
                assert obs["image_data"] is not None
                await rand_pool.close_session(sid)

            await asyncio.gather(_one(0), _one(1))
            if rand_pool._bg_reset_tasks:
                await asyncio.gather(*list(rand_pool._bg_reset_tasks))
        er_stats = rand_pool.get_stats()
        assert er_stats["completed_groups"] == 2
        assert er_stats["eager_reset_hits"] == 1
        rand_pool.stop()

        # Verify sub-cohort sharding: group_size=4 on cohort_size=2 splits into 2 cohorts.
        shard_pool = RoboDojoGroupCohortPool(
            tasks=["put_bottles_into_dustbin"],
            gpu_ids=[0],
            cohorts_per_gpu=2,
            cohort_size=2,
            actor_factory=lambda *args: TinyActor(),
        )
        await shard_pool.start()

        async def _sharded(slot: int):
            sid = f"shard_g99_s{slot}"
            await shard_pool.open_session(
                sid,
                {
                    "task_name": "put_bottles_into_dustbin",
                    "group_id": 99,
                    "group_size": 4,
                    "layout_id": slot,
                },
            )
            await shard_pool.step_session(sid, zero_action)
            await shard_pool.close_session(sid)

        await asyncio.gather(*(_sharded(i) for i in range(4)))
        sh_stats = shard_pool.get_stats()
        assert sh_stats["completed_groups"] == 2
        assert sh_stats["completed_steps"] == 2
        shard_pool.stop()

    asyncio.run(_run())
