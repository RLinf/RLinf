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
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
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
from rlinf.envs.layout import EnvLayout, resolve_env_worker_interpreter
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


def test_hetero_env_assigns_rank_blocks_and_interpreters():
    mode_cfg = _hetero_mode(
        libero=_env(
            "libero",
            4,
            python_interpreter_path="/opt/venv/libero/bin/python",
        ),
        robodojo=_env(
            "robodojo",
            2,
            python_interpreter_path="/opt/venv/robodojo/bin/python",
        ),
    )
    layout = EnvLayout(mode_cfg, world_size=3, path="env.train")

    hosted = [(a.name, a.rank, a.world_size) for a in map(layout.assign, range(3))]

    assert hosted == [
        ("libero", 0, 2),
        ("libero", 1, 2),
        ("robodojo", 0, 1),
    ]
    assert layout.python_interpreter_path(0) == "/opt/venv/libero/bin/python"
    assert layout.python_interpreter_path(2) == "/opt/venv/robodojo/bin/python"
    assert layout.python_interpreter_path(1) == layout.python_interpreter_path(0)


def test_one_rank_keeps_a_single_interpreter_across_train_and_eval():
    env = {
        "envs": {
            "libero": _env(
                "libero",
                1,
                python_interpreter_path="/opt/venv/libero/bin/python",
            ),
            "robodojo": _env(
                "robodojo",
                1,
                python_interpreter_path="/opt/venv/robodojo/bin/python",
            ),
        }
    }
    cfg = OmegaConf.create(
        {
            "runner": {"only_eval": False, "val_check_interval": 1},
            "env": {"train": env, "eval": env},
        }
    )

    assert resolve_env_worker_interpreter(cfg, 1, 2) == "/opt/venv/robodojo/bin/python"
    assert EnvWorker.python_interpreter_for_rank(0, 2, cfg) == (
        "/opt/venv/libero/bin/python"
    )

    cfg.env.eval.envs.robodojo.python_interpreter_path = "/opt/venv/other/bin/python"
    with pytest.raises(ValueError, match="two interpreters"):
        resolve_env_worker_interpreter(cfg, 1, 2)

    # Setting python_interpreter_path on only a subset of envs fails fast.
    partial_cfg = OmegaConf.create(
        {
            "runner": {"only_eval": False, "val_check_interval": -1},
            "env": {
                "train": {
                    "envs": {
                        "libero": _env(
                            "libero",
                            1,
                            python_interpreter_path="/opt/venv/libero/bin/python",
                        ),
                        "robodojo": _env("robodojo", 1),
                    }
                }
            },
        }
    )
    with pytest.raises(ValueError, match="Set it on every env, or on none"):
        resolve_env_worker_interpreter(partial_cfg, 0, 2)

    # Setting python_interpreter_path on train but omitting it on eval fails fast.
    one_sided_cfg = OmegaConf.create(
        {
            "runner": {"only_eval": False, "val_check_interval": 1},
            "env": {
                "train": env,
                "eval": {
                    "envs": {
                        "libero": _env("libero", 1),
                        "robodojo": _env("robodojo", 1),
                    }
                },
            },
        }
    )
    with pytest.raises(ValueError, match="only one of them sets"):
        resolve_env_worker_interpreter(one_sided_cfg, 0, 2)

    # task_type="embodied_eval" resolves env.eval even when only_eval=False and val_check_interval=-1.
    eval_task_cfg = OmegaConf.create(
        {
            "runner": {
                "task_type": "embodied_eval",
                "only_eval": False,
                "val_check_interval": -1,
            },
            "env": {"eval": env},
        }
    )
    assert (
        resolve_env_worker_interpreter(eval_task_cfg, 1, 2)
        == "/opt/venv/robodojo/bin/python"
    )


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


def test_eval_resolves_the_behavior_budget_before_combining_envs():
    mode = _hetero_mode(
        radio=_env(
            "behavior", 8, max_episode_steps=73, max_steps_per_rollout_epoch=None
        ),
        libero=_env("libero", 8),
    )
    cfg = OmegaConf.create({"env": {"eval": mode}})
    OmegaConf.set_struct(cfg, True)

    validate_eval_env_cfg(cfg, 2, 1, num_action_chunks=8)

    envs = cfg.env.eval.envs
    assert envs.radio.is_eval
    assert envs.radio.max_episode_steps == 73
    assert envs.radio.max_steps_per_rollout_epoch == 80
    assert cfg.env.eval.max_steps_per_rollout_epoch == 80
    assert envs.libero == _env("libero", 8)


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


@pytest.mark.parametrize(
    ("recipe", "env_type", "chunk_size"),
    [
        ("robodojo_put_bottles_into_dustbin_ppo_openpi_pi05", "robodojo", 50),
        ("robolab_banana_in_bowl_ppo_openpi_pi05", "robolab", 15),
    ],
)
def test_robodojo_and_robolab_training_recipes_compose(
    recipe, env_type, chunk_size, monkeypatch
):
    from pathlib import Path

    from hydra import compose, initialize_config_dir

    root = Path(__file__).resolve().parents[2]
    monkeypatch.setenv("REPO_PATH", str(root))
    monkeypatch.setenv("EMBODIED_PATH", str(root / "examples/embodiment"))
    config_dir = root / "examples/embodiment/config"
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        cfg = compose(config_name=recipe)
    OmegaConf.resolve(cfg)

    assert cfg.env.train.env_type == env_type
    assert cfg.env.train.auto_reset
    assert not cfg.env.train.enable_offload
    assert cfg.actor.model.num_action_chunks == chunk_size
    if env_type == "robolab":
        assert cfg.actor.model.openpi_data.norm_stats_path.endswith(
            "assets/droid/norm_stats.json"
        )
    samples = (
        cfg.env.train.total_num_envs
        * cfg.env.train.rollout_epoch
        * (cfg.env.train.max_steps_per_rollout_epoch // chunk_size)
    )
    assert samples % cfg.actor.global_batch_size == 0


def test_robolab_chunk_exposes_terminal_data_and_execution_mask(monkeypatch):
    from types import SimpleNamespace

    from rlinf.envs.sim.robolab.robolab_env import RoboLabEnv

    def _robolab_obs(num_envs: int) -> dict:
        return {
            "main_images": np.zeros((num_envs, 8, 8, 3), dtype=np.uint8),
            "wrist_images": np.zeros((num_envs, 8, 8, 3), dtype=np.uint8),
            "states": np.zeros((num_envs, 8), dtype=np.float32),
            "task_descriptions": ["put the banana in the bowl"] * num_envs,
            "active_mask": np.ones(num_envs, dtype=bool),
        }

    env = object.__new__(RoboLabEnv)
    env.num_envs = 2
    env._closed = True
    env.cfg = OmegaConf.create({"video_cfg": {"save_video": False}, "is_eval": False})
    terminal_obs = _robolab_obs(2)
    reset_obs = _robolab_obs(2)
    reset_obs["states"][0, 0] = 1

    result = {
        "observation": reset_obs,
        "final_observation": terminal_obs,
        "final_mask": np.array([True, False]),
        "executed_steps": np.array([2, 3]),
        "rewards": np.array([[0, 1, 0], [0, 0, 0]], dtype=np.float32),
        "terminations": np.array(
            [[False, False, True], [False, False, False]], dtype=bool
        ),
        "truncations": np.zeros((2, 3), dtype=bool),
        "episode": {
            "success_once": np.array([1, 0], dtype=np.float32),
            "return": np.array([1, 0], dtype=np.float32),
            "episode_len": np.array([2, 3], dtype=np.float32),
            "reward": np.array([0.5, 0], dtype=np.float32),
        },
    }
    # Simulate Ray Plasma read-only NumPy deserialization.
    for value in (
        result["final_mask"],
        result["executed_steps"],
        result["rewards"],
        result["terminations"],
        result["truncations"],
        *result["episode"].values(),
    ):
        value.setflags(write=False)

    class RemoteChunkStep:
        def remote(self, actions, collect_frames=False):
            del actions, collect_frames
            return result

    env._process = SimpleNamespace(chunk_step=RemoteChunkStep())
    monkeypatch.setattr(
        "rlinf.envs.sim.robolab.robolab_env.ray.get", lambda value: value
    )

    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        observations, rewards, terminations, truncations, infos = env.chunk_step(
            np.zeros((2, 3, 8), dtype=np.float32)
        )

    assert not [w for w in caught if "not writable" in str(w.message)]

    assert len(observations) == len(infos) == 1
    assert rewards.shape == terminations.shape == truncations.shape == (2, 3)
    assert "executed_mask" not in infos[0]
    assert infos[0]["valid_action_mask"].tolist() == [
        [True, True, False],
        [True, True, True],
    ]
    assert infos[0]["_final_observation"].tolist() == [True, False]
    assert infos[0]["final_info"]["episode"]["return"].tolist() == [1, 0]
    assert observations[0]["states"][0, 0].item() == 1
    assert infos[0]["final_observation"]["states"][0, 0].item() == 0


def test_robolab_process_done_flags_and_partial_reset_contract():
    from types import SimpleNamespace

    from rlinf.envs.sim.robolab.robolab_process import RoboLabProcess

    process_cls = RoboLabProcess.__ray_metadata__.modified_class

    def _raw_obs(value: float) -> dict:
        return {
            "image_obs": {
                "over_shoulder_left_camera": torch.full(
                    (1, 4, 4, 3), int(value), dtype=torch.uint8
                ),
                "wrist_cam": torch.zeros((1, 4, 4, 3), dtype=torch.uint8),
            },
            "proprio_obs": {
                "arm_joint_pos": torch.full((1, 7), value, dtype=torch.float32),
                "gripper_pos": torch.zeros((1, 1), dtype=torch.float32),
            },
        }

    def _make_process(
        *, auto_reset: bool, max_steps: int | None, finish_on_step: int | None
    ):
        events: list[tuple[str, Any]] = []
        step_counter = {"n": 0}

        class FakeRecorder:
            def export_episodes(self, env_ids=None):
                events.append(("export_episodes", list(env_ids)))

            def set_episode_index(self, episode_index, env_ids=None):
                events.append(("set_episode_index", episode_index, list(env_ids)))

        class FakeEnv:
            device = torch.device("cpu")

            def __init__(self):
                self._frozen_envs = torch.zeros(1, dtype=torch.bool)
                self._pre_step_frozen = torch.zeros(1, dtype=torch.bool)
                self._env_results = {}
                self._env_term_step = {}
                self._has_stepped = True
                self.recorder_manager = FakeRecorder()

            @property
            def active_env_ids(self):
                return (~self._frozen_envs).nonzero(as_tuple=False).squeeze(-1).tolist()

            def step(self, action):
                del action
                step_counter["n"] += 1
                if finish_on_step is not None and step_counter["n"] == finish_on_step:
                    self._frozen_envs[0] = True
                    self._env_results[0] = True
                return _raw_obs(float(step_counter["n"])), None, None, None, {}

            def get_env_results(self):
                return [
                    {
                        "env_id": 0,
                        "success": self._env_results.get(0),
                        "step": step_counter["n"],
                    }
                ]

            def reset(self, seed=None, env_ids=None):
                del seed
                assert not self._has_stepped
                events.append(("env.reset", env_ids.tolist()))
                return _raw_obs(99.0), {}

        proc = object.__new__(process_cls)
        proc.env = FakeEnv()
        proc._image_tools = SimpleNamespace(resize_with_pad=lambda img, h, w: img)
        proc._end_episode = lambda env: events.append(("end_episode", None))
        proc._get_current_subtask_info = lambda env, env_id=0: {"score": 0.5}
        proc.enable_subtask = False
        proc.prompt = "pick"
        proc.timeline = SimpleNamespace(is_playing=lambda: True)
        proc.kit_app = SimpleNamespace(update=lambda: None)
        proc.num_envs = 1
        proc.max_steps = max_steps
        proc.auto_reset = auto_reset
        proc.steps = np.zeros(1, dtype=np.int32)
        proc.finished = np.zeros(1, dtype=bool)
        proc.success = np.zeros(1, dtype=np.float32)
        proc.score = np.zeros(1, dtype=np.float32)
        proc.episode_indices = np.arange(1, dtype=np.int64)
        proc.last_obs = _raw_obs(0.0)
        proc.episode_open = True
        return proc, events

    # Eval (auto_reset=False): done appears once at finishing step, not duplicated at -1,
    # and no final_observation/final_mask is emitted (avoiding double-pack and duplicate video frames).
    eval_proc, _ = _make_process(auto_reset=False, max_steps=10, finish_on_step=2)
    pack_calls = {"n": 0}
    orig_pack = eval_proc._pack_obs

    def _counting_pack(*args, **kwargs):
        pack_calls["n"] += 1
        return orig_pack(*args, **kwargs)

    eval_proc._pack_obs = _counting_pack
    eval_res = eval_proc.chunk_step(np.zeros((1, 4, 8), dtype=np.float32))
    assert eval_res["terminations"].tolist() == [[False, True, False, False]]
    assert not eval_res["truncations"].any()
    assert eval_res["final_observation"] is None
    assert eval_res["final_mask"] is None
    assert pack_calls["n"] == 1

    # Training (auto_reset=True) timeout: done folds cleanly to -1, recorder exports before reset,
    # public env.reset(env_ids=...) supplies fresh post-reset obs, and episode index advances after.
    train_proc, events = _make_process(
        auto_reset=True, max_steps=2, finish_on_step=None
    )
    train_res = train_proc.chunk_step(np.zeros((1, 4, 8), dtype=np.float32))
    assert not train_res["terminations"].any()
    assert train_res["truncations"].tolist() == [[False, False, False, True]]
    assert train_res["observation"]["states"][0, 0].item() == 99.0
    assert train_res["final_observation"]["states"][0, 0].item() == 2.0
    assert events == [
        ("export_episodes", [0]),
        ("env.reset", [0]),
        ("set_episode_index", 1, [0]),
    ]

    # Training (auto_reset=True) mid-chunk success folds rewards alongside terminations onto -1.
    train_success_proc, _ = _make_process(
        auto_reset=True, max_steps=10, finish_on_step=2
    )
    train_success_res = train_success_proc.chunk_step(
        np.zeros((1, 4, 8), dtype=np.float32)
    )
    assert train_success_res["rewards"].tolist() == [[0.0, 0.0, 0.0, 1.0]]
    assert train_success_res["terminations"].tolist() == [[False, False, False, True]]
    assert not train_success_res["truncations"].any()

    # Multi-env mid-chunk timeout: slot 0 times out at step 2 while slot 1 stays active to step 4.
    # Slot 0 is frozen immediately and final_observation keeps its step-2 snapshot, not step-4 obs.
    def _multi_raw_obs(values: list[float]) -> dict:
        return {
            "image_obs": {
                "over_shoulder_left_camera": torch.stack(
                    [torch.full((4, 4, 3), int(v), dtype=torch.uint8) for v in values]
                ),
                "wrist_cam": torch.zeros((len(values), 4, 4, 3), dtype=torch.uint8),
            },
            "proprio_obs": {
                "arm_joint_pos": torch.stack(
                    [torch.full((7,), v, dtype=torch.float32) for v in values]
                ),
                "gripper_pos": torch.zeros((len(values), 1), dtype=torch.float32),
            },
        }

    frozen_during_steps: list[list[bool]] = []
    multi_step = {"n": 0}

    class MultiFakeEnv:
        device = torch.device("cpu")

        def __init__(self):
            self._frozen_envs = torch.zeros(2, dtype=torch.bool)
            self._pre_step_frozen = torch.zeros(2, dtype=torch.bool)
            self._env_results = {}
            self._env_term_step = {}
            self._has_stepped = True
            self.recorder_manager = None

        @property
        def active_env_ids(self):
            return (~self._frozen_envs).nonzero(as_tuple=False).squeeze(-1).tolist()

        def step(self, action):
            del action
            multi_step["n"] += 1
            frozen_during_steps.append(self._frozen_envs.tolist())
            # Overwrite both slots every step to confirm slot 0's snapshot came from step 2.
            val = float(multi_step["n"])
            return _multi_raw_obs([val * 10.0, val]), None, None, None, {}

        def get_env_results(self):
            return [
                {"env_id": i, "success": None, "step": multi_step["n"]}
                for i in range(2)
            ]

        def reset(self, seed=None, env_ids=None):
            del seed, env_ids
            return _multi_raw_obs([99.0, float(multi_step["n"])]), {}

    multi_proc = object.__new__(process_cls)
    multi_proc.env = MultiFakeEnv()
    multi_proc._image_tools = SimpleNamespace(resize_with_pad=lambda img, h, w: img)
    multi_proc._end_episode = lambda env: None
    multi_proc._get_current_subtask_info = lambda env, env_id=0: {"score": 0.5}
    multi_proc.enable_subtask = False
    multi_proc.prompt = "pick"
    multi_proc.timeline = SimpleNamespace(is_playing=lambda: True)
    multi_proc.kit_app = SimpleNamespace(update=lambda: None)
    multi_proc.num_envs = 2
    multi_proc.max_steps = 4
    multi_proc.auto_reset = True
    multi_proc.steps = np.array([2, 0], dtype=np.int32)
    multi_proc.finished = np.zeros(2, dtype=bool)
    multi_proc.success = np.zeros(2, dtype=np.float32)
    multi_proc.score = np.zeros(2, dtype=np.float32)
    multi_proc.episode_indices = np.arange(2, dtype=np.int64)
    multi_proc.last_obs = _multi_raw_obs([0.0, 0.0])
    multi_proc.episode_open = True

    multi_res = multi_proc.chunk_step(np.zeros((2, 3, 8), dtype=np.float32))
    # Slot 0 hit max_steps=4 at sub-step 2, so sub-step 3 saw slot 0 frozen.
    assert frozen_during_steps == [[False, False], [False, False], [True, False]]
    assert multi_res["final_mask"].tolist() == [True, False]
    assert multi_res["final_observation"]["states"][0, 0].item() == 20.0
    assert multi_res["observation"]["states"][0, 0].item() == 99.0
    assert multi_res["observation"]["states"][1, 0].item() == 3.0


def test_hetero_model_envs_config_validation(monkeypatch):
    from pathlib import Path

    from hydra import compose, initialize_config_dir
    from omegaconf import open_dict

    from rlinf.config import validate_model_envs

    root = Path(__file__).resolve().parents[2]
    config_dir = root / "examples/embodiment/config"
    monkeypatch.setenv("EMBODIED_PATH", str(config_dir.parent))
    monkeypatch.setenv("REPO_PATH", str(root))
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        cfg = compose(config_name="libero_robodojo_robolab_ppo_openpi_pi05")

    validate_model_envs(cfg, cfg.actor.model)
    validate_env_policy_fields(cfg, cfg.actor.model)
    resolve_env_mode_cfg(cfg.env.train, "env.train", env_world_size=3)
    train_layout = EnvLayout(cfg.env.train, 3, "env.train")
    validate_env_training_cfg(
        cfg,
        train_layout,
        stage_num=cfg.rollout.pipeline_stage_num,
        actor_world_size=1,
    )
    validate_eval_env_cfg(
        cfg,
        env_world_size=3,
        stage_num=cfg.rollout.pipeline_stage_num,
        num_action_chunks=cfg.actor.model.num_action_chunks,
    )
    assert cfg.actor.model.model_path == cfg.rollout.model.model_path
    assert list(cfg.env.train.envs) == ["libero", "robodojo", "robolab"]
    assert list(cfg.actor.model.envs) == ["libero", "robodojo", "robolab"]

    # Unknown env key under model.envs is rejected.
    unknown_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    with open_dict(unknown_cfg):
        unknown_cfg.actor.model.envs.missing = {
            "config_name": "pi05_libero",
            "action_dim": 7,
        }
    with pytest.raises(AssertionError, match=r"model\.envs\.missing must name"):
        validate_model_envs(unknown_cfg, unknown_cfg.actor.model)

    # Multi-env model.envs under NFT is rejected at config validation.
    nft_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    with open_dict(nft_cfg):
        nft_cfg.algorithm.loss_type = "embodied_nft"
    with pytest.raises(AssertionError, match="NFT training requires"):
        validate_model_envs(nft_cfg, nft_cfg.actor.model)

    # OpenPI eval task also supports model.envs.
    eval_task_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    with open_dict(eval_task_cfg):
        eval_task_cfg.actor.model.openpi.task = "eval"
    validate_model_envs(eval_task_cfg, eval_task_cfg.actor.model)

    # Unsupported OpenPI tasks, short_memory=True, and unknown keys fail fast.
    for bad_task in ("dagger", "dsrl", "sft", None):
        bad_task_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
        with open_dict(bad_task_cfg):
            bad_task_cfg.actor.model.openpi.task = bad_task
        with pytest.raises(AssertionError, match="OpenPI task 'rl' or 'eval'"):
            validate_model_envs(bad_task_cfg, bad_task_cfg.actor.model)

    short_mem_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    with open_dict(short_mem_cfg):
        short_mem_cfg.actor.model.openpi.short_memory = True
    with pytest.raises(AssertionError, match=r"openpi\.short_memory=True"):
        validate_model_envs(short_mem_cfg, short_mem_cfg.actor.model)

    typo_key_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    with open_dict(typo_key_cfg):
        typo_key_cfg.actor.model.envs.libero.norm_stat_path = "/tmp/stats.json"
    with pytest.raises(AssertionError, match="norm_stat_path"):
        validate_model_envs(typo_key_cfg, typo_key_cfg.actor.model)

    # only_eval validates model.envs strictly against env.eval.envs, not unused env.train.envs.
    only_eval_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    with open_dict(only_eval_cfg):
        only_eval_cfg.runner.only_eval = True
        del only_eval_cfg.env.eval.envs["robolab"]
    with pytest.raises(AssertionError, match=r"env\.eval\.envs"):
        validate_model_envs(only_eval_cfg, only_eval_cfg.actor.model)

    # Models that have not registered per-env validation fail fast.
    unsupported_cfg = OmegaConf.create(
        {
            "env": {"train": _hetero_mode(libero=_env("libero", 2))},
            "actor": {
                "model": {
                    "model_type": "openvla",
                    "envs": {"libero": {"action_dim": 7}},
                }
            },
        }
    )
    with pytest.raises(ValueError, match="not supported by model_type='openvla'"):
        validate_model_envs(unsupported_cfg, unsupported_cfg.actor.model)


@pytest.mark.parametrize(
    ("config_name", "env_type"),
    [
        ("robodojo_put_bottles_into_dustbin_ppo_openpi_pi05", "robodojo"),
        ("robolab_banana_in_bowl_ppo_openpi_pi05", "robolab"),
    ],
)
def test_robodojo_and_robolab_reject_enable_offload(monkeypatch, config_name, env_type):
    from pathlib import Path
    from types import SimpleNamespace

    from hydra import compose, initialize_config_dir

    import rlinf.config as config_module

    root = Path(__file__).resolve().parents[2]
    config_dir = root / "examples/embodiment/config"
    monkeypatch.setenv("EMBODIED_PATH", str(config_dir.parent))
    monkeypatch.setenv("REPO_PATH", str(root))
    monkeypatch.setattr(config_module, "Cluster", lambda: None)
    monkeypatch.setattr(
        config_module,
        "HybridComponentPlacement",
        lambda _cfg, _cluster: SimpleNamespace(get_world_size=lambda _name: 1),
    )
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        cfg = compose(config_name=config_name)

    validate_embodied_cfg(cfg)

    train_offload_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    train_offload_cfg.env.train.enable_offload = True
    with pytest.raises(
        AssertionError, match=f"enable_offload must be false for {env_type}"
    ):
        validate_embodied_cfg(train_offload_cfg)

    eval_offload_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    eval_offload_cfg.env.eval.enable_offload = True
    with pytest.raises(
        AssertionError, match=f"enable_offload must be false for {env_type}"
    ):
        validate_embodied_cfg(eval_offload_cfg)


@pytest.fixture
def behavior_processes(monkeypatch):
    from rlinf.envs.sim.behavior import behavior_env

    processes = []

    def launch(cfg, num_envs):
        process = mock.Mock()
        process.get_activity_name.remote.return_value = "turning_on_radio"
        # A reset identifies each row by its actor and local index.
        index = len(processes)
        process.reset.remote.side_effect = lambda rows, *, instance_ids=None: (
            [(index, row) for row in rows],
            [{} for row in rows],
        )

        def step(actions, rows):
            assert actions.shape == (num_envs, 1, 1)
            rewards = actions[rows, 0, 0]
            dones = [False] * len(rows)
            return [rows], [rewards], [dones], [dones], [[{} for row in rows]]

        process.chunk_step.remote.side_effect = step
        processes.append(process)
        return process

    monkeypatch.setattr(behavior_env, "BehaviorProcess", mock.Mock(remote=launch))
    monkeypatch.setattr(behavior_env.ray, "get", lambda results: results)
    monkeypatch.setattr(behavior_env.ray, "kill", mock.Mock())
    return processes


@pytest.mark.parametrize(
    "num_envs,num_processes,num_stages",
    [(4, 2, 2), (4, 2, 1), (4, 4, 2), (4, 1, 2), (6, 2, 3)],
    ids=[
        "two-stages-two-processes",
        "single-stage-round-robin",
        "two-stages-with-idle-processes",
        "two-stages-one-process",
        "three-stages-two-processes",
    ],
)
def test_behavior_stage_dispatch_and_result_order(
    behavior_processes, num_envs, num_processes, num_stages, request
):
    from rlinf.envs.sim.behavior.behavior_env import BehaviorProcessPool

    cfg = OmegaConf.create(
        {"total_num_envs": num_envs, "num_env_subprocess": num_processes}
    )
    worker = SimpleNamespace(group_world_size=1)
    count = num_envs // num_stages
    for stage in range(num_stages):
        pool, start = BehaviorProcessPool.acquire_shared(cfg, worker, count)
        request.addfinalizer(BehaviorProcessPool.release_shared)
        assert len(behavior_processes) == num_processes
        assert pool.env_processes == behavior_processes
        assert start == stage * count
        observations, _ = pool.env_reset_slice(start, count)
        assert observations == [
            (i % num_processes, i // num_processes) for i in range(start, start + count)
        ]
        active = {actor for actor, row in observations}

        actions = torch.arange(start + 1, start + count + 1).reshape(count, 1, 1)
        _, rewards, _, _, _ = pool.env_chunk_step_slice(start, count, actions)
        assert rewards[0].tolist() == actions[:, 0, 0].tolist()
        for index, process in enumerate(behavior_processes):
            assert process.reset.remote.call_count == int(index in active)
            assert process.chunk_step.remote.call_count == int(index in active)
            process.reset_mock()


def test_behavior_online_sampling_requires_one_scene_per_process(behavior_processes):
    from rlinf.envs.sim.behavior.behavior_env import BehaviorProcessPool

    cfg = OmegaConf.create({"omni_config": {"task": {"online_object_sampling": True}}})
    with pytest.raises(ValueError, match="one scene per simulator process"):
        BehaviorProcessPool(cfg, total_num_envs=2, num_env_subprocess=1)
    assert not behavior_processes

    pool = BehaviorProcessPool(cfg, total_num_envs=2, num_env_subprocess=2)
    assert pool.env_reset_slice(1, 1)[0] == [(1, 0)]


def test_behavior_scene_state_reports_task_bindings_and_world_geometry(monkeypatch):
    from rlinf.envs.sim.behavior.behavior_env import BehaviorProcess

    state_types = ModuleType("omnigibson.object_states")
    state_types.AABB, state_types.Open, state_types.ToggledOn = (
        object(),
        object(),
        object(),
    )
    transforms = ModuleType("omnigibson.utils.transform_utils")
    transforms.relative_pose_transform = lambda pos, orn, base, _: (pos - base, orn)
    monkeypatch.setitem(sys.modules, "omnigibson.object_states", state_types)
    monkeypatch.setitem(sys.modules, "omnigibson.utils.transform_utils", transforms)

    quat = torch.tensor([0.0, 0.0, 0.0, 1.0])

    class Entity(SimpleNamespace):
        __eq__ = object.__eq__
        __hash__ = object.__hash__

    def entity(name, category, point, fixed):
        return Entity(
            name=name,
            category=category,
            fixed_base=fixed,
            n_joints=0,
            scale=torch.ones(3),
            links={},
            states={},
            get_position_orientation=lambda: (torch.tensor(point), quat),
        )

    robot = entity("agent", "robot", [1.0, 2.0, 0.0], False)
    can = entity("soda_1", "soda", [2.0, 2.0, 0.5], False)
    center = torch.tensor([2.0, 2.0, 0.55])
    extents = torch.tensor([0.06, 0.06, 0.1])
    can.get_base_aligned_bbox = mock.Mock(return_value=(center, quat, extents, None))
    can.states[state_types.AABB] = mock.Mock()
    can.states[state_types.AABB].get_value.return_value = (
        center - extents / 2,
        center + extents / 2,
    )
    table = entity("table_1", "table", [1.0, 2.0, 0.3], True)
    table.states[state_types.AABB] = can.states[state_types.AABB]

    def collision_box(lo, hi):
        return SimpleNamespace(aabb=(torch.tensor(lo), torch.tensor(hi)))

    table.links["body"] = SimpleNamespace(
        is_meta_link=False,
        collision_meshes={
            "left": collision_box([0, 0, 0], [1, 1, 1]),
            "right": collision_box([4, 0, 0], [5, 1, 1]),
        },
    )
    scope = {
        "agent": robot,
        "can": can,
        "support": table,
        "missing": None,
        "system": SimpleNamespace(name="material"),
    }
    task = SimpleNamespace(
        get_agent=lambda env, idx: robot,
        object_scopes=[scope],
        object_instance_to_category={k: k for k in [*scope, "future"]},
    )
    worker = BehaviorProcess.__ray_metadata__.modified_class.__new__(
        BehaviorProcess.__ray_metadata__.modified_class
    )
    worker._static_collision_boxes = {}
    worker.use_legacy_proprio = False
    worker.env = SimpleNamespace(
        task=task,
        scenes=[SimpleNamespace(objects=[robot, table, can])],
        episode_steps=[42],
        get_obs=mock.Mock(return_value=(["obs"], {})),
    )
    obs, scene = worker.get_scene_state(0)

    assert obs == ["obs"] and scene["scene_step"] == 42
    assert scene["base_pose_world"] == [1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    assert {r["task_key"]: r["status"] for r in scene["task_objects"]} == {
        "agent": "bound",
        "can": "bound",
        "support": "bound",
        "missing": "unbound",
        "system": "unreadable",
        "future": "unbound",
    }
    record = scene["objects"]["soda_1"]
    assert record["pose"] == [1.0, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0]
    assert record["obb_world"] == {
        "center": center.tolist(),
        "orientation": quat.tolist(),
        "extents": extents.tolist(),
    }
    assert record["aabb_world"]["min"] == (center - extents / 2).tolist()
    assert scene["objects"]["table_1"]["collision_aabbs_world"] == [
        {"min": [0, 0, 0], "max": [1, 1, 1]},
        {"min": [4, 0, 0], "max": [5, 1, 1]},
    ]
    worker.env.get_obs.assert_called_once_with(env_indices=[0])


@pytest.mark.parametrize("skip_intermediate_renders", [False, True])
def test_behavior_process_forwards_indexed_actions(skip_intermediate_renders):
    from rlinf.envs.sim.behavior.behavior_env import BehaviorProcess

    cls = BehaviorProcess.__ray_metadata__.modified_class
    worker = cls.__new__(cls)
    worker.env = mock.Mock()
    worker.skip_intermediate_renders = skip_intermediate_renders
    worker.use_legacy_proprio = False
    actions = torch.arange(1.0, 9.0).reshape(4, 2, 1)
    rewards = torch.tensor([1.0, 0.0])
    terminated = torch.tensor([True, False])
    truncated = torch.tensor([False, True])
    infos = [{"done": {"success": True}}, {"done": {"success": False}}]

    for rows in ([2, 3], [0, 1]):
        worker.env.step.return_value = (rows, rewards, terminated, truncated, infos)
        obs, result_rewards, terms, truncs, result_infos = worker.chunk_step(
            actions, rows
        )
        need_first_obs = not skip_intermediate_renders
        assert obs == (rows if need_first_obs else None, rows)
        torch.testing.assert_close(torch.stack(result_rewards), rewards.repeat(2, 1))
        assert torch.stack(terms).tolist() == [[True, False], [True, False]]
        assert torch.stack(truncs).tolist() == [[False, True], [False, True]]
        assert result_infos == (infos, infos)

        calls = worker.env.step.call_args_list
        assert len(calls) == 2
        for timestep, call in enumerate(calls):
            torch.testing.assert_close(call.args[0], actions[rows, timestep])
            need_obs = need_first_obs or timestep == 1
            assert call.kwargs == {
                "env_indices": rows,
                "get_obs": need_obs,
                "render": need_obs,
            }
        worker.env.reset_mock()


@pytest.mark.parametrize(
    "episode,budget,auto_reset,expected",
    [
        (None, None, False, (151, 160)),
        (49, None, False, (49, 64)),
        (65, 32, False, (65, 32)),
        (49, 96, True, (49, 96)),
        (49, 96, False, None),
    ],
)
def test_behavior_eval_config_resolves_step_limits(
    monkeypatch, tmp_path, episode, budget, auto_reset, expected
):
    import hydra

    from rlinf import config

    root = Path(__file__).resolve().parents[2]
    monkeypatch.setenv("EMBODIED_PATH", str(root / "examples/embodiment"))
    monkeypatch.setenv("OMNIGIBSON_DATA_PATH", str(tmp_path))
    if episode is None:
        stats = tmp_path / "2026-challenge-task-instances/metadata/task.jsonl"
        stats.parent.mkdir(parents=True)
        stats.write_text('{"task_name": "turning_on_radio", "length": 100}\n')

    with hydra.initialize_config_dir(
        version_base="1.1", config_dir=str(root / "evaluations/behavior")
    ):
        cfg = hydra.compose(
            config_name="behavior_openpi_pi05_eval",
            overrides=[
                "env.eval.omni_config.task.activity_name=turning_on_radio",
                "rollout.model.num_action_chunks=32",
                "++env.eval.early_stop_on_done=false",
            ],
        )
    cfg.env.eval.max_episode_steps = episode
    cfg.env.eval.max_steps_per_rollout_epoch = budget
    cfg.env.eval.auto_reset = auto_reset
    monkeypatch.setattr(config, "Cluster", mock.Mock())
    monkeypatch.setattr(
        config,
        "HybridComponentPlacement",
        lambda *_: mock.Mock(get_world_size=lambda _: 1),
    )
    if expected is None:
        with pytest.raises(ValueError, match="max_steps_per_rollout_epoch"):
            config.validate_embodied_cfg(cfg)
    else:
        config.validate_embodied_cfg(cfg)
        assert (
            cfg.env.eval.max_episode_steps,
            cfg.env.eval.max_steps_per_rollout_epoch,
        ) == expected
        assert cfg.env.eval.is_eval


@pytest.mark.parametrize("depth", [False, True])
def test_behavior_camera_batch(depth):
    from rlinf.envs.sim.behavior.behavior_env import BehaviorEnv

    env = BehaviorEnv.__new__(BehaviorEnv)
    env.num_envs, env.task_description = 2, "turn on the radio"
    views = ["zed_link", "left_realsense_link", "right_realsense_link"]
    scenes = []
    for row in range(2):
        sensors = {"proprio": torch.tensor([row])}
        for view, link in enumerate(views):
            height = 4 if view == 0 else 2
            value = 10 * row + view
            camera = {"rgb": torch.full((height, 3, 4), value, dtype=torch.uint8)}
            if depth:
                size = (height, 3, 1) if view == 1 else (height, 3)
                camera["depth_linear"] = torch.full(size, value + 0.5)
            sensors[f"{link}:Camera:0"] = camera
        scenes.append({"robot": sensors})

    obs = env._wrap_obs(scenes)
    assert obs["main_images"].shape == (2, 4, 3, 3)
    assert obs["wrist_images"][:, :, 0, 0, 0].tolist() == [[1, 2], [11, 12]]
    if depth:
        assert obs["main_depths"].shape == (2, 4, 3)
        assert obs["main_depths"][:, 0, 0].tolist() == [0.5, 10.5]
        assert obs["extra_view_depths"].shape == (2, 2, 2, 3)
        assert obs["extra_view_depths"][:, :, 0, 0].tolist() == [
            [1.5, 2.5],
            [11.5, 12.5],
        ]
    else:
        assert "main_depths" not in obs and "extra_view_depths" not in obs


@pytest.fixture
def behavior_config():
    root = Path(__file__).resolve().parents[2]
    return OmegaConf.load(root / "examples/embodiment/config/env/behavior_r1pro.yaml")


def _make_behavior_chunk_env(
    cfg, num_envs, monkeypatch, *, auto_reset=False, ignore_terminations=False
):
    from rlinf.envs.sim.behavior.behavior_env import BehaviorEnv

    monkeypatch.setattr(BehaviorEnv, "device", "cpu")
    cfg.is_eval = True
    cfg.max_episode_steps = 5
    cfg.auto_reset = auto_reset
    cfg.ignore_terminations = ignore_terminations
    cfg.enable_offload = True
    cfg.enable_init_offload = False
    env = BehaviorEnv(cfg, num_envs, 0, 1, SimpleNamespace(group_world_size=1))
    env.pool, env.pool_offset = mock.Mock(), 0
    env.pool.env_reset_slice.return_value = ([0] * num_envs, [{}] * num_envs)
    monkeypatch.setattr(env, "_wrap_obs", lambda rows: rows)
    return env


def test_behavior_fixed_eval_last_chunk(behavior_config, monkeypatch):
    env = _make_behavior_chunk_env(behavior_config, 1, monkeypatch)

    def step(offset, count, actions):
        observations = [[value] for value in actions[0, :, 0].tolist()]
        rewards = list(actions[:, :, 0].T.float())
        terminations = [torch.tensor([False]) for _ in observations]
        timeouts = [torch.tensor([value == 4]) for [value] in observations]
        return (
            observations,
            rewards,
            terminations,
            timeouts,
            [[{}] for _ in observations],
        )

    env.pool.env_chunk_step_slice.side_effect = step
    actions = torch.arange(6).reshape(1, 6, 1)
    env.reset()
    env.chunk_step(actions[:, :3])
    obs, rewards, terminated, truncated, _ = env.chunk_step(actions[:, 3:])
    assert obs == [[3], [4]]
    assert rewards.tolist() == [[3, 4]]
    assert not terminated.any() and truncated.tolist() == [[False, True]]
    with pytest.raises(RuntimeError, match="Reset"):
        env.chunk_step(actions)
    assert env.pool.env_chunk_step_slice.call_count == 2
    env.reset()
    assert len(env.chunk_step(actions)[0]) == 5


@pytest.mark.parametrize("auto_reset", [False, True])
@pytest.mark.parametrize("ignore_terminations", [False, True])
def test_behavior_chunk_end_flags(
    behavior_config, monkeypatch, auto_reset, ignore_terminations
):
    env = _make_behavior_chunk_env(
        behavior_config,
        4,
        monkeypatch,
        auto_reset=auto_reset,
        ignore_terminations=ignore_terminations,
    )
    # The four scenes succeed, time out, do both, or keep running on the first step.
    success = torch.tensor([True, False, True, False])
    timeout = torch.tensor([False, True, True, False])
    clear = torch.zeros_like(success)
    env.pool.env_chunk_step_slice.return_value = (
        [[1] * 4, [2] * 4],
        [torch.zeros(4), torch.zeros(4)],
        [success, clear],
        [timeout, clear],
        [
            [{"done": {"success": done}} for done in step.tolist()]
            for step in (success, clear)
        ],
    )
    env.reset()
    obs, _, terminated, truncated, infos = env.chunk_step(torch.zeros(4, 2, 1))
    assert not terminated[:, 0].any() and not truncated[:, 0].any()
    assert terminated[:, -1].tolist() == (
        [False] * 4 if ignore_terminations else success.tolist()
    )
    assert truncated[:, -1].tolist() == [ignore_terminations, True, True, False]

    assert env.pool.env_reset_slice.call_count == 1 + auto_reset
    if auto_reset:
        assert obs[-1][:3] == [0, 0, 0]
        assert infos[-1]["final_observation"] == [2] * 4
        assert infos[-1]["_final_observation"].tolist() == [True, True, True, False]
        assert infos[-1]["_final_info"].tolist() == [True, True, True, False]
        episode = infos[-1]["final_info"]["episode"]
    else:
        assert obs[-1] == [2] * 4
        assert "final_observation" not in infos[-1]
        episode = infos[-1]["episode"]
    assert episode["success_once"].tolist() == success.tolist()


@pytest.mark.parametrize("has_pose", [True, False])
def test_behavior_cached_instance_prepares_only_requested_scene(
    behavior_config, monkeypatch, tmp_path, has_pose
):
    og = pytest.importorskip("omnigibson")
    from rlinf.envs.sim.behavior.instance_loader import ActivityInstanceLoader

    monkeypatch.setattr(og, "sim", mock.Mock())
    task_cfg = behavior_config.omni_config.task
    task_cfg.activity_instance_dir = str(tmp_path)
    task_cfg.activity_instance_id = 301
    task_cfg.instance_file_format = "tro_state"
    task_cfg.instance_resample_mode = "disabled"
    path = tmp_path / (
        f"house_task_{task_cfg.activity_name}_{task_cfg.activity_definition_id}_301_template-tro_state.json"
    )
    pose = {"position": [1.0, 2.0, 3.0], "orientation": [0.0, 0.0, 0.0, 1.0]}
    state = {"radio": {"value": 42}}
    if has_pose:
        state["robot_poses"] = {"robot": [pose]}
    path.write_text(json.dumps(state))
    loader = ActivityInstanceLoader.from_omni_cfg(behavior_config.omni_config)
    scenes = [mock.Mock(idx=i) for i in range(2)]
    objects = [mock.Mock(), mock.Mock()]
    robot = mock.Mock(model="R1Pro", n_joints=0)
    task = mock.Mock(
        object_scopes=[{"radio": obj} for obj in objects], presampled_pose_key=None
    )
    initial_pose = ([4.0, 5.0, 0.0], [0.0, 0.0, 1.0, 0.0])
    robot.get_position_orientation.return_value = initial_pose
    other_robot = mock.Mock()
    task.get_agent.side_effect = lambda env, idx: (other_robot, robot)[idx]
    env = SimpleNamespace(num_envs=2, scenes=scenes, task=task)
    loader.prepare_reset(env, [1])
    other_robot.set_position_orientation.assert_not_called()
    assert not scenes[0].method_calls and not objects[0].method_calls
    objects[1].load_state.assert_called_once_with({"value": 42}, serialized=False)
    scenes[1].update_initial_file.assert_called_once_with()
    if has_pose:
        position, orientation = robot.set_position_orientation.call_args.args
        assert (
            torch.as_tensor(position).tolist() == pose["position"]
            and torch.as_tensor(orientation).tolist() == pose["orientation"]
        )
        assert robot.set_position_orientation.call_args.kwargs == {"frame": "scene"}
        write_metadata = scenes[1].write_task_metadata
        write_metadata.assert_called_once_with(key="robot_poses", data=mock.ANY)
        (saved_pose,) = write_metadata.call_args.kwargs["data"]["robot"]
        assert {
            field: torch.as_tensor(value).tolist()
            for field, value in saved_pose.items()
        } == pose
    else:
        robot.set_position_orientation.assert_called_once_with(
            *initial_pose, frame="scene"
        )
        scenes[1].write_task_metadata.assert_called_once_with(
            key="robot_poses", data=None
        )

    # The next instance has no pose after a rollout moved the robot.
    robot.get_position_orientation.return_value = ([9.0, 9.0, 0.0], initial_pose[1])
    state.pop("robot_poses", None)
    for pose_fields in ({}, {"robot_poses": {}}, {"robot_poses": {"robot": []}}):
        path.write_text(json.dumps({**state, **pose_fields}))
        robot.set_position_orientation.reset_mock()
        loader.prepare_reset(env, [1])
        robot.set_position_orientation.assert_called_once_with(
            *initial_pose, frame="scene"
        )
        scenes[1].write_task_metadata.assert_called_with(key="robot_poses", data=None)
    assert not scenes[0].method_calls and not objects[0].method_calls
