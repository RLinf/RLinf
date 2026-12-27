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

import multiprocessing
import os
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir

from rlinf.envs import EnvRegistry
from rlinf.envs.process.host import ProcessEnv


def _build_go2_env(cfg):
    return EnvRegistry.get(cfg.env_type).resolve_env_cls(cfg)(cfg, cfg.total_num_envs)


def _reset_observations(seed: int) -> torch.Tensor:
    config_dir = Path(__file__).resolve().parents[3] / "examples/embodiment/config"
    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        cfg = compose(
            config_name="isaaclab_go2_c_ppo",
            overrides=[f"actor.seed={seed}", "env.train.total_num_envs=4"],
        ).env.train
    cfg.init_params.asset_root = os.environ.get("GO2_ASSET_ROOT")
    env = ProcessEnv(
        lambda: _build_go2_env(cfg),
        start_method="spawn",
        rpc_timeout_s=180.0,
        default_num_envs=cfg.total_num_envs,
    )
    try:
        observations = []
        for _ in range(2):
            obs, _ = env.reset()
            observations.append(obs["states"].cpu())
            del obs
        return torch.stack(observations)
    finally:
        env.close()


def test_go2_stairs_seeded_resets():
    first = _reset_observations(0)
    replay = _reset_observations(0)
    other = _reset_observations(2)
    assert first.shape == (2, 4, 235)
    assert torch.isfinite(first).all()
    torch.testing.assert_close(replay, first, rtol=0, atol=1e-5)

    # The stair task samples the forward command without observation noise.
    forward = first[:, :, 9]
    assert ((0.4 <= forward) & (forward <= 0.9)).all()
    assert not torch.equal(forward[0], forward[1])
    assert not torch.equal(forward, other[:, :, 9])


def _check_registered_height_rewards(verified):
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True, device="cpu").app
    try:
        from isaaclab_tasks.utils import load_cfg_from_registry

        from rlinf.envs.sim.isaaclab.tasks import go2

        go2.register_go2_tasks()
        for task_id, weight, target in (
            (go2.FLAT, -4.0, 0.40),
            (go2.ROUGH, -10.0, 0.38),
            (go2.STAIRS, -3.5, 0.42),
        ):
            cfg = load_cfg_from_registry(task_id, "env_cfg_entry_point")
            term = cfg.rewards.base_height
            assert term.func is go2.terrain_base_height_l2
            assert term.weight == weight
            assert term.params["target_height"] == target
            assert term.params["asset_cfg"].name == "robot"
            assert term.params["sensor_cfg"].name == "height_scanner"
        verified.set()
    finally:
        app.close()


def test_go2_registered_height_rewards():
    # Kit shutdown can exit its process before pytest receives an assertion.
    ctx = multiprocessing.get_context("spawn")
    verified = ctx.Event()
    process = ctx.Process(target=_check_registered_height_rewards, args=(verified,))
    process.start()
    process.join()
    assert process.exitcode == 0 and verified.is_set()
