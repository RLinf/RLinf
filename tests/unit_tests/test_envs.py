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

from typing import Any

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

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

    import rlinf.envs as envs_module

    monkeypatch.setattr(envs_module, "get_env_cls", get_env_cls)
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
    worker.env_list = []
    worker.eval_env_list = []
    # The last of 4 workers is the second of the 2 hosting ManiSkill.
    worker.train_assignment = EnvLayout(mode_cfg, 4, "env.train").assign(3)
    worker.eval_assignment = None

    worker.update_env_cfg()
    envs = worker._setup_env_and_wrappers(
        worker.train_assignment,
        num_envs_per_stage=2,
        insert_delay=False,
    )
    try:
        assert requested == ["maniskill"]
        assert all(isinstance(env, envs_module.SyncEnvClient) for env in envs)
        assert created == [("maniskill", 2, 2, 4), ("maniskill", 2, 3, 4)]
        assert mode_cfg.envs.maniskill.override_cfg.scene == "second"
    finally:
        worker._close_env_clients()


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
            "rollout": {
                "rollout_backend": "sglang",
                "sglang": {"backend_type": "server"},
            },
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

    # OpenPI eval and cfg tasks also support model.envs.
    for ok_task in ("eval", "cfg"):
        task_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
        with open_dict(task_cfg):
            task_cfg.actor.model.openpi.task = ok_task
        validate_model_envs(task_cfg, task_cfg.actor.model)

    # Unsupported OpenPI tasks, short_memory=True, and unknown keys fail fast.
    for bad_task in ("dagger", "dsrl", "sft", None):
        bad_task_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
        with open_dict(bad_task_cfg):
            bad_task_cfg.actor.model.openpi.task = bad_task
        with pytest.raises(AssertionError, match="OpenPI task 'rl', 'eval', or 'cfg'"):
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
        "EmbodiedComponentPlacement",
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


class _Bench2DexFakeRuntime:
    """Minimal spawnable simulator stand-in exercising Bench2DexEnv contracts."""

    def __init__(self, shard: int, stride: int, *, crash_on_chunk: bool = False):
        self.episode_index = shard
        self.episode_stride = stride
        self.crash_on_chunk = crash_on_chunk
        self.control_steps = 0
        self.last_seed = None
        self.last_reset_state_id = None
        self.terminated = False

    def _obs(self):
        import numpy as np

        frame = np.full((4, 4, 3), self.control_steps % 255, dtype=np.uint8)
        return {
            "images": {
                "cam_stereo_left": frame,
                "cam_stereo_right": frame,
                "cam_wrist_left": frame,
                "cam_wrist_right": frame,
            },
            "state": np.zeros(4, dtype=np.float32),
            "instruction": "bench2dex test task",
        }

    def _info(self, *, done: bool = False):
        info = {
            "control_steps": self.control_steps,
            "episode_return": float(done),
            "success_once": done,
            "episode_index": self.episode_index - self.episode_stride,
            "seed": self.last_seed,
            "reset_state_id": self.last_reset_state_id,
        }
        if done:
            info["metrics"] = {"stable_success": True, "final_distance_m": 0.01}
        return info

    def reset(self, seed=None, *, reset_state_id=None):
        self.last_seed = seed
        self.last_reset_state_id = reset_state_id
        self.control_steps = 0
        self.terminated = False
        self.episode_index += self.episode_stride
        return self._obs(), self._info()

    def chunk_step(self, actions, *, capture_intermediate_observations=True):
        import os

        if self.crash_on_chunk:
            os._exit(42)
        if self.terminated:
            return []
        transitions = []
        for idx in range(len(actions)):
            self.control_steps += 1
            done = self.control_steps >= 2
            self.terminated = done
            capture = (
                capture_intermediate_observations or idx == len(actions) - 1 or done
            )
            transitions.append(
                (
                    self._obs() if capture else None,
                    1.0 if done else 0.0,
                    done,
                    False,
                    self._info(done=done),
                )
            )
            if done:
                break
        return transitions

    def close(self):
        return None


def _bench2dex_failing_init_runtime():
    raise RuntimeError("boom during Bench2Dex child init")


def _bench2dex_fake_source(tmp_path):
    import yaml

    source = tmp_path / "bench2dex_src"
    (source / "scenes").mkdir(parents=True)
    (source / "robots").mkdir(parents=True)
    (source / "scenes" / "test_task.yaml").write_text(
        yaml.safe_dump(
            {
                "description": "test task",
                "metrics": {"expert_time_step": 60},
            }
        )
    )
    (source / "scenes" / "no_budget_task.yaml").write_text(
        yaml.safe_dump({"description": "no budget", "metrics": {}})
    )
    (source / "robots" / "active_dof_maps.yml").write_text(
        yaml.safe_dump(
            {
                "robots": {
                    "test_bot": {
                        "full_dof": 4,
                        "active_dof": 4,
                        "full_joint_names": ["j0", "j1", "j2", "j3"],
                        "active_indices": [0, 1, 2, 3],
                    }
                }
            }
        )
    )
    assets = tmp_path / "assets"
    assets.mkdir()
    return source, assets


def _bench2dex_base_params(source, assets):
    return {
        "source_path": str(source),
        "assets_path": str(assets),
        "task": "test_task",
        "embodiment": "test_bot",
        "collect_config": "configs/collect/default.yaml",
        "physics_dt": 0.0166666,
        "control_decimation": 3,
        "max_control_steps": None,
        "success_reward_coef": 1.0,
        "cameras": {
            "main": "cam_stereo_left",
            "extra": ["cam_stereo_right"],
            "wrist": ["cam_wrist_left", "cam_wrist_right"],
        },
    }


def test_bench2dex_spec_validation_and_episode_loading(tmp_path):
    from rlinf.envs.sim.bench2dex.spec import (
        Bench2DexSpec,
        load_episodes,
        validate_active_joint_targets,
        validate_bench2dex_env_cfg,
    )

    source, assets = _bench2dex_fake_source(tmp_path)
    params = _bench2dex_base_params(source, assets)

    spec = Bench2DexSpec.from_config(params)
    assert spec.action_dim == 4
    assert spec.max_control_steps == 30

    # Non-finite or non-positive physics_dt fails fast.
    for bad_dt in (0.0, -0.01, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="physics_dt"):
            Bench2DexSpec.from_config({**params, "physics_dt": bad_dt})

    # Scene without expert_time_step uses fallback_control_steps.
    no_budget = Bench2DexSpec.from_config(
        {**params, "task": "no_budget_task"}, fallback_control_steps=12
    )
    assert no_budget.max_control_steps == 12

    # Anchor pool + seeded manifest loading.
    anchors = tmp_path / "anchors"
    anchors.mkdir()
    (anchors / "episode_000002.hdf5").write_bytes(b"a")
    (anchors / "episode_000001.hdf5").write_bytes(b"b")
    loaded = load_episodes({"anchor_dir": str(anchors)})
    assert [ep.anchor_hdf5.name for ep in loaded] == [
        "episode_000001.hdf5",
        "episode_000002.hdf5",
    ]
    manifest = load_episodes(
        {
            "anchor_dir": str(anchors),
            "episode_manifest": [
                {"anchor_hdf5": str(anchors / "episode_000002.hdf5"), "seed": 77}
            ],
        }
    )
    assert len(manifest) == 1 and manifest[0].seed == 77

    # validate_bench2dex_env_cfg rejects invalid success_reward_coef upfront.
    cfg = OmegaConf.create(
        {
            "rollout": {"pipeline_stage_num": 1},
            "env": {"enable_offload": False},
            "runner": {},
            "algorithm": {
                "group_size": 1,
                "adv_type": "gae",
                "reward_type": "chunk_level",
                "logprob_type": "chunk_level",
            },
        }
    )
    env_cfg = OmegaConf.create(
        {
            "total_num_envs": 2,
            "auto_reset": False,
            "ignore_terminations": False,
            "use_fixed_reset_state_ids": False,
            "max_episode_steps": 30,
            "max_steps_per_rollout_epoch": 30,
            "init_params": params,
        }
    )
    model_cfg = OmegaConf.create(
        {
            "model_type": "openpi",
            "action_dim": 4,
            "num_action_chunks": 2,
            "openpi": {
                "config_name": "pi05_bench2dex",
                "action_horizon": 2,
                "model_action_dim": 4,
                "image_keys": [
                    "base_0_rgb",
                    "base_1_rgb",
                    "left_wrist_0_rgb",
                    "right_wrist_0_rgb",
                ],
            },
        }
    )
    validate_bench2dex_env_cfg(cfg, env_cfg, model_cfg, 1, "train", actor_world_size=1)
    for bad_coef in (-1.0, float("nan"), float("inf"), True):
        bad_env = OmegaConf.create(OmegaConf.to_container(env_cfg, resolve=True))
        bad_env.init_params.success_reward_coef = bad_coef
        with pytest.raises(ValueError, match="success_reward_coef"):
            validate_bench2dex_env_cfg(
                cfg, bad_env, model_cfg, 1, "train", actor_world_size=1
            )

    with pytest.raises(ValueError, match="finite"):
        validate_active_joint_targets([[0.0, float("nan"), 0.0, 0.0]], action_dim=4)


def test_bench2dex_evaluation_channels_and_sparse_asset_split():
    from rlinf.envs.sim.bench2dex.evaluation import (
        apply_asset_split,
        configure_profile,
        normalize_profile,
    )

    assert normalize_profile("cov") == "cov_only"
    assert normalize_profile("inv") == "inv_only"
    assert normalize_profile("inv+cov") == "inv_cov"
    with pytest.raises(ValueError, match="Bench2Dex channel"):
        normalize_profile("bogus")

    cov_cfg = configure_profile({}, "cov")
    assert cov_cfg["spatial"]["object_pose"]["enabled"] is True
    assert cov_cfg["appearance"]["background"]["enabled"] is False

    inv_cfg = configure_profile({}, "inv")
    assert inv_cfg["appearance"]["background"]["enabled"] is True
    assert inv_cfg["spatial"]["object_pose"]["enabled"] is False

    # apply_asset_split must safely populate sparse configs without KeyError.
    sparse = apply_asset_split({}, "seen")
    assert sparse["asset_split"] == "seen"
    assert sparse["appearance"]["background"]["asset_split"] == "seen"
    assert sparse["appearance"]["table_surface"]["asset_split"] == "seen"
    assert sparse["clutter"]["tabletop"]["asset_split"] == "seen"


def test_bench2dex_gpu_routing_and_isaac_env_cleanup(tmp_path, monkeypatch):
    import sys
    import types

    from rlinf.envs.sim.bench2dex.runtime import (
        _resolve_physical_gpu,
        launch_bench2dex_app,
    )
    from rlinf.envs.sim.bench2dex.spec import Bench2DexSpec

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,5")
    assert _resolve_physical_gpu("cuda:0") == 2
    assert _resolve_physical_gpu("cuda:1") == 5
    with pytest.raises(ValueError, match="outside CUDA_VISIBLE_DEVICES"):
        _resolve_physical_gpu("cuda:2")
    with pytest.raises(ValueError, match="nonnegative"):
        _resolve_physical_gpu("cuda:-1")

    source, assets = _bench2dex_fake_source(tmp_path)
    params = _bench2dex_base_params(source, assets)
    params["device"] = "cuda:1"
    spec = Bench2DexSpec.from_config(params)

    monkeypatch.setenv("ISAAC_PATH", "/stale/isaac")
    monkeypatch.setenv("EXP_PATH", "/stale/exp")
    monkeypatch.setenv("CARB_APP_PATH", "/stale/carb")

    captured = {}

    class _FakeAppLauncher:
        def __init__(self, args):
            captured["args"] = args
            captured["env_cleared"] = all(
                k not in os.environ for k in ("ISAAC_PATH", "EXP_PATH", "CARB_APP_PATH")
            )
            self.app = types.SimpleNamespace(close=lambda: None)

    import importlib.util
    import os

    isaaclab_mod = types.ModuleType("isaaclab")
    isaaclab_app_mod = types.ModuleType("isaaclab.app")
    isaaclab_app_mod.AppLauncher = _FakeAppLauncher
    isaaclab_mod.app = isaaclab_app_mod
    utils_mod = types.ModuleType("utils")
    rendering_mod = types.ModuleType("utils.isaac_rendering")
    rendering_mod.configure_headless_camera_parity_experience = lambda *a, **k: None
    utils_mod.isaac_rendering = rendering_mod

    sdk_root = tmp_path / "fake_isaacsim"
    (sdk_root / "kit").mkdir(parents=True)
    orig_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a, **k: (
            types.SimpleNamespace(submodule_search_locations=[str(sdk_root)])
            if name == "isaacsim"
            else orig_find_spec(name, *a, **k)
        ),
    )
    monkeypatch.setitem(sys.modules, "isaaclab", isaaclab_mod)
    monkeypatch.setitem(sys.modules, "isaaclab.app", isaaclab_app_mod)
    monkeypatch.setitem(sys.modules, "utils", utils_mod)
    monkeypatch.setitem(sys.modules, "utils.isaac_rendering", rendering_mod)
    monkeypatch.chdir(tmp_path)

    _, kit_root = launch_bench2dex_app(params, spec, shard=0)
    try:
        assert captured["env_cleared"] is True
        assert captured["args"].device == "cuda:1"
        assert "--/renderer/activeGpu=5" in captured["args"].kit_args
    finally:
        if kit_root is not None:
            import shutil

            shutil.rmtree(kit_root, ignore_errors=True)


def test_bench2dex_env_lifecycle_reset_step_and_chunk_contracts(tmp_path, monkeypatch):
    from functools import partial

    from rlinf.envs.sim.bench2dex import bench2dex_env as mod
    from rlinf.envs.sim.bench2dex.venv import Bench2DexSubprocEnvWorker
    from rlinf.envs.venv import EnvWorker, SubprocEnvWorker

    # F7: worker inherits EnvWorker directly, not SubprocEnvWorker.
    assert issubclass(Bench2DexSubprocEnvWorker, EnvWorker)
    assert not issubclass(Bench2DexSubprocEnvWorker, SubprocEnvWorker)

    source, assets = _bench2dex_fake_source(tmp_path)
    params = _bench2dex_base_params(source, assets)

    def _fake_make(_cfg, _seed, shard, shards):
        return _Bench2DexFakeRuntime(shard, shards)

    monkeypatch.setattr(mod, "make_bench2dex_runtime", _fake_make)

    cfg = OmegaConf.create(
        {
            "seed": 11,
            "auto_reset": False,
            "ignore_terminations": False,
            "use_fixed_reset_state_ids": False,
            "skip_intermediate_renders": True,
            "is_eval": True,
            "rollout_epoch": 1,
            "max_episode_steps": 30,
            "init_params": params,
        }
    )
    env = mod.Bench2DexEnv(
        cfg, num_envs=2, seed_offset=0, total_num_processes=1, worker_info=None
    )
    try:
        # F3: reset accepts Gymnasium options=None and forwards seed.
        obs, info = env.reset(seed=123, options={"unused": True})
        assert info["seed"] == [123, 123]
        assert obs["states"].shape == (2, 4)

        # Single-step contract via Bench2DexEnv.step().
        step_obs, step_rew, step_term, step_trunc, step_info = env.step(
            torch.zeros((2, 4))
        )
        assert step_obs["states"].shape == (2, 4)
        assert step_rew.shape == (2,)
        assert not step_term.any()
        assert "action_steps" not in step_info

        # F12 + F15: skip_intermediate_renders keeps len(obs) == len(infos) == 1
        # and omits unconsumed action_steps.
        chunk_obs, chunk_rew, chunk_term, _, chunk_infos = env.chunk_step(
            torch.zeros((2, 3, 4))
        )
        assert len(chunk_obs) == 1
        assert len(chunk_infos) == 1
        assert chunk_rew.shape == (2, 3)
        assert chunk_term.any()
        assert "action_steps" not in chunk_infos[0]

        # Multi-round eval rotation resets episode_index after completing 2 episodes.
        _, round1_info = env.reset()
        assert env._eval_round == 1
        assert round1_info["episode_index"] == [0, 1]

        # Offload rejects active episodes, succeeds once episodes terminate.
        with pytest.raises(RuntimeError, match="completed episodes"):
            env.offload()
        env.chunk_step(torch.zeros((2, 2, 4)))
        env.offload()
        assert env.env is None
        _, after_offload = env.reset()
        assert after_offload["episode_index"] == [0, 1]
    finally:
        env.close()

    # F4: closed env rejects reset(), step(), and chunk_step() without mutating eval round.
    prev_round = env._eval_round
    env._round_episodes_completed = env._episodes_per_round
    with pytest.raises(RuntimeError, match="closed Bench2Dex"):
        env.reset()
    assert env._eval_round == prev_round
    with pytest.raises(RuntimeError, match="closed Bench2Dex"):
        env.step(torch.zeros((2, 4)))
    with pytest.raises(RuntimeError, match="closed Bench2Dex"):
        env.chunk_step(torch.zeros((2, 2, 4)))

    # Subprocess crash (os._exit) and init-failure traceback propagation.
    def _crashing_make(_cfg, _seed, shard, shards):
        return _Bench2DexFakeRuntime(shard, shards, crash_on_chunk=(shard == 0))

    monkeypatch.setattr(mod, "make_bench2dex_runtime", _crashing_make)
    crash_env = mod.Bench2DexEnv(
        cfg, num_envs=2, seed_offset=0, total_num_processes=1, worker_info=None
    )
    try:
        crash_env.reset()
        with pytest.raises(RuntimeError, match="exit code 42"):
            crash_env.chunk_step(torch.zeros((2, 1, 4)))
    finally:
        crash_env.close()

    # Init failure closes sibling workers via _close_workers and surfaces child traceback.
    monkeypatch.setattr(
        mod,
        "make_bench2dex_runtime",
        lambda _cfg, _seed, shard, shards: (
            _bench2dex_failing_init_runtime()
            if shard == 1
            else _Bench2DexFakeRuntime(shard, shards)
        ),
    )
    with pytest.raises(RuntimeError, match="boom during Bench2Dex child init"):
        mod.Bench2DexEnv(
            cfg, num_envs=2, seed_offset=0, total_num_processes=1, worker_info=None
        )
    del partial


def test_bench2dex_run_all_channels_multi_chunk_and_fail_fast(tmp_path, monkeypatch):
    import json
    import sys
    import types
    from dataclasses import dataclass
    from pathlib import Path

    import evaluations.bench2dex.run_all_channels as runner

    assert runner.parse_gpu_ids("2,3") == ["2", "3"]
    with pytest.raises(ValueError, match="GPU IDs"):
        runner.parse_gpu_ids("0,0")
    assert runner.plan_batches(6, 2, 2, 4) == [(1, 4, 2, 2), (5, 2, 2, 2)]

    # F48: non-zero / non-contiguous GPU IDs must be placed directly in
    # component_placement instead of hardcoded 0..N-1.
    cmd_23 = runner.channel_command(
        tmp_path,
        "bench2dex_task22_openpi_pi05_eval",
        "none",
        4,
        1,
        tmp_path / "out",
        tmp_path,
        0,
        0,
        "unseen",
        [],
        num_envs=2,
        gpu_ids=["2", "3"],
    )
    assert r"+cluster.component_placement={env\, rollout:2\,3}" in cmd_23

    # Stub external Bench2Dex benchmark.results module for multi-chunk summary merge.
    @dataclass
    class _Row:
        scene: str
        episode_index: int
        success: bool

    bench_pkg = types.ModuleType("benchmark")
    results_mod = types.ModuleType("benchmark.results")

    def _load(directory):
        data = json.loads((directory / "rows.json").read_text())
        return [_Row(**item) for item in data]

    def _write(output, policy_name, rows):
        output.mkdir(parents=True, exist_ok=True)
        n = len(rows)
        succ = sum(r.success for r in rows)
        (output / "summary.json").write_text(
            json.dumps(
                {
                    "metadata": {
                        "policy_name": policy_name,
                        "n_episodes": n,
                        "successes": succ,
                    },
                    "core_metrics": {"completion": {"success_rate": succ / max(n, 1)}},
                }
            )
        )

    results_mod.load_episode_results = _load
    results_mod.write_results = _write
    bench_pkg.results = results_mod
    monkeypatch.setitem(sys.modules, "benchmark", bench_pkg)
    monkeypatch.setitem(sys.modules, "benchmark.results", results_mod)

    calls = []

    seen_envs = []

    def _fake_run(cmd, env=None, check=False):
        del check
        calls.append(cmd)
        seen_envs.append(env)
        out_arg = next(
            a for a in cmd if a.startswith("env.eval.init_params.output_dir=")
        )
        start = int(
            next(
                a for a in cmd if a.startswith("env.eval.init_params.start_episode=")
            ).split("=")[1]
        )
        epochs = int(
            next(a for a in cmd if a.startswith("env.eval.rollout_epoch=")).split("=")[
                1
            ]
        )
        envs = int(
            next(a for a in cmd if a.startswith("env.eval.total_num_envs=")).split("=")[
                1
            ]
        )
        channel = next(
            a
            for a in cmd
            if a.startswith("env.eval.init_params.generalization_profile=")
        ).split("=")[1]
        if channel == "cov_only":
            return types.SimpleNamespace(returncode=1)
        out_dir = Path(out_arg.split("=", 1)[1])
        # Multi-GPU runs write per-rank shards under shards/<rank:06d>.
        placement = next(
            a for a in cmd if a.startswith("+cluster.component_placement=")
        )
        shard_count = placement.split(":", 1)[1].rstrip("}").count(r"\,") + 1
        rows = [
            {"scene": "s", "episode_index": start + i, "success": (start + i) % 2 == 1}
            for i in range(epochs * envs)
        ]
        if shard_count == 1:
            shard_dirs = [out_dir]
        else:
            shard_dirs = [
                out_dir / "shards" / f"{rank:06d}" for rank in range(shard_count)
            ]
        for rank, sdir in enumerate(shard_dirs):
            sdir.mkdir(parents=True, exist_ok=True)
            (sdir / "rows.json").write_text(json.dumps(rows[rank::shard_count]))
            (sdir / "summary.json").write_text(
                json.dumps({"metadata": {"policy_name": "pi05"}})
            )
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setattr(runner.subprocess, "run", _fake_run)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    anchor_dir = tmp_path / "anchors"
    anchor_dir.mkdir()
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    monkeypatch.setenv("BENCH2DEX_PATH", str(src_dir))
    monkeypatch.setenv("BENCH2DEX_ANCHOR_DIR", str(anchor_dir))

    # Multi-chunk run succeeds across 2 chunks on non-zero GPUs 2,3 and stops
    # fail-fast on failing `cov` channel without launching `inv`.
    out_root = tmp_path / "out_failfast"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_all_channels",
            "bench2dex_task22_openpi_pi05_eval",
            "--channels",
            "none,cov,inv",
            "--num-episodes",
            "4",
            "--num-envs",
            "2",
            "--episodes-per-process",
            "2",
            "--gpu-id",
            "2,3",
            "--output-root",
            str(out_root),
        ],
    )
    with pytest.raises(SystemExit) as exc_info:
        runner.main()
    assert exc_info.value.code == 1
    assert all(r"+cluster.component_placement={env\, rollout:2\,3}" in c for c in calls)
    assert all("CUDA_VISIBLE_DEVICES" not in e for e in seen_envs)
    tsv_lines = (out_root / "success_rates.tsv").read_text().strip().splitlines()
    assert len(tsv_lines) == 3  # header + none (ok) + cov (failed); inv skipped
    assert tsv_lines[1].startswith("none\tok\t4\t2\t")
    assert tsv_lines[2].startswith("cov\tfailed\t")


def test_bench2dex_clear_scene_detaches_annotators_then_destroys_hydra_textures(
    monkeypatch,
):
    import sys
    import types

    from rlinf.envs.sim.bench2dex.runtime import Bench2DexRuntime

    events = []

    omni_mod = types.ModuleType("omni")
    rep_pkg = types.ModuleType("omni.replicator")
    rep_core = types.ModuleType("omni.replicator.core")

    def _destroy(*args, **kwargs):
        events.append(("destroy_hydra_textures", args, kwargs))

    rep_core.vp_manager = types.SimpleNamespace(destroy_hydra_textures=_destroy)
    rep_pkg.core = rep_core
    omni_mod.replicator = rep_pkg
    monkeypatch.setitem(sys.modules, "omni", omni_mod)
    monkeypatch.setitem(sys.modules, "omni.replicator", rep_pkg)
    monkeypatch.setitem(sys.modules, "omni.replicator.core", rep_core)

    annotator = types.SimpleNamespace(
        detach=lambda paths: events.append(("annotator.detach", list(paths)))
    )
    registry = {"rgb": [annotator]}
    cam = types.SimpleNamespace(
        _render_product_paths=["/Render/OmniverseKit/HydraTextures/Replicator"],
        _rep_registry=registry,
    )

    rt = object.__new__(Bench2DexRuntime)
    rt.camera_rig = types.SimpleNamespace(
        _cameras={"cam0": cam},
        close=lambda: events.append(("camera_rig.close",)),
    )
    rt.contact_reader = types.SimpleNamespace(
        close=lambda: events.append(("contact_reader.close",))
    )
    rt.runtime = None
    rt._clear_scene()

    assert registry == {}
    assert events == [
        ("annotator.detach", ["/Render/OmniverseKit/HydraTextures/Replicator"]),
        ("destroy_hydra_textures", (), {}),
        ("camera_rig.close",),
        ("contact_reader.close",),
    ]


@pytest.mark.parametrize(
    ("config_dir_rel", "config_name"),
    [
        ("examples/embodiment/config", "bench2dex_task22_ppo_openpi_pi05"),
        ("examples/embodiment/config", "bench2dex_task22_critic_warmup_openpi_pi05"),
        ("examples/embodiment/config", "bench2dex_task22_async_ppo_openpi_pi05"),
        ("examples/embodiment/config", "bench2dex_task64_ppo_openpi_pi05"),
        ("examples/embodiment/config", "bench2dex_task64_async_ppo_openpi_pi05"),
        ("examples/embodiment/config", "bench2dex_task64_grpo_openpi_pi05"),
        ("tests/e2e_tests/embodied", "bench2dex_ppo_openpi_pi05"),
        ("tests/e2e_tests/embodied", "bench2dex_async_ppo_openpi_pi05"),
        ("tests/e2e_tests/evaluations", "bench2dex_openpi_pi05_eval"),
    ],
)
def test_bench2dex_recipes_compose_and_validate(
    tmp_path, monkeypatch, config_dir_rel, config_name
):
    from pathlib import Path
    from types import SimpleNamespace

    import yaml
    from hydra import compose, initialize_config_dir

    import rlinf.config as config_module

    root = Path(__file__).resolve().parents[2]
    source = tmp_path / "bench2dex_src"
    (source / "scenes").mkdir(parents=True)
    (source / "robots").mkdir(parents=True)
    (source / "scenes" / "22_tool_box_loading.yaml").write_text(
        yaml.safe_dump({"description": "t22", "metrics": {"expert_time_step": 1362}})
    )
    (source / "scenes" / "64_sports_ball_cup_sort.yaml").write_text(
        yaml.safe_dump({"description": "t64", "metrics": {"expert_time_step": 1330}})
    )
    (source / "robots" / "active_dof_maps.yml").write_text(
        yaml.safe_dump(
            {
                "robots": {
                    "multi_panda_with_orca": {
                        "full_dof": 40,
                        "active_dof": 40,
                        "full_joint_names": [f"j{i}" for i in range(40)],
                        "active_indices": list(range(40)),
                    },
                    "multi_panda_with_allegro": {
                        "full_dof": 32,
                        "active_dof": 32,
                        "full_joint_names": [f"j{i}" for i in range(32)],
                        "active_indices": list(range(32)),
                    },
                }
            }
        )
    )
    assets = tmp_path / "assets"
    assets.mkdir()
    anchors = tmp_path / "anchors"
    anchors.mkdir()
    monkeypatch.setenv("REPO_PATH", str(root))
    monkeypatch.setenv("BENCH2DEX_PATH", str(source))
    monkeypatch.setenv("BENCH2DEX_ASSETS_PATH", str(assets))
    monkeypatch.setenv("BENCH2DEX_ANCHOR_DIR", str(anchors))
    monkeypatch.setenv("BENCH2DEX_PI05_PATH", str(tmp_path / "pi05"))
    monkeypatch.setattr(config_module, "Cluster", lambda: None)
    monkeypatch.setattr(
        config_module,
        "EmbodiedComponentPlacement",
        lambda _cfg, _cluster: SimpleNamespace(get_world_size=lambda _name: 1),
    )

    with initialize_config_dir(
        config_dir=str(root / config_dir_rel), version_base=None
    ):
        cfg = compose(config_name=config_name)
    validate_embodied_cfg(cfg)

    # F13: invalid algorithm.bootstrap_type fails fast in validate_embodied_cfg.
    if not (
        cfg.runner.get("only_eval", False)
        or cfg.runner.get("task_type") == "embodied_eval"
    ):
        bad_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
        bad_cfg.algorithm.bootstrap_type = "invalid_mode"
        with pytest.raises(ValueError, match="Unsupported bootstrap_type"):
            validate_embodied_cfg(bad_cfg)
