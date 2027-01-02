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

"""World-model env episode handling and the BWM and Wan backends."""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from rlinf.envs.sim.world_model import registry


class _ConstantRewardModel(torch.nn.Module):
    def __init__(self, reward: float):
        super().__init__()
        self.reward = reward

    def predict_rew(self, frames):
        return torch.full((frames.shape[0],), self.reward, device=frames.device)


class _BlankFrameBackend:
    """World-model backend that draws blank frames; the reward model scores a constant."""

    supports_kir = False
    condition_frame_length = 2
    image_size = (8, 8)

    def __init__(self, cfg, device):
        self.chunk = cfg.chunk
        self.last_seeds = None

    @staticmethod
    def load_reward_model(cfg):
        return _ConstantRewardModel(cfg.unit_test_reward)

    def reward_instructions(self, env):
        return None

    def open_session(self, env_ids, init_frames, init_actions, seeds):
        self.last_seeds = list(seeds)

    def generate(self, env_ids, actions):
        return torch.zeros(len(env_ids), 3, self.chunk, *self.image_size)

    def close_session(self, env_ids):
        pass

    def offload(self):
        pass

    def onload(self):
        pass


def _blank_world_model_env(tmp_path, monkeypatch, *, reward, **overrides):
    from rlinf.envs.sim.world_model.env import WorldModelEnv

    monkeypatch.setitem(registry._REGISTRY, "unit_test_blank", _BlankFrameBackend)
    frame = {
        "image": np.zeros((8, 8, 3), dtype=np.uint8),
        "task": "adjust the bottle",
        "delta_action": np.zeros(14, dtype=np.float32),
    }
    for episode in range(2):
        np.save(tmp_path / f"episode_{episode}.npy", np.array([frame, frame]))
    cfg = OmegaConf.create(
        {
            "backend": "unit_test_blank",
            "wm_env_type": "robotwin",
            "seed": 0,
            "auto_reset": True,
            "ignore_terminations": True,
            "max_episode_steps": 4,
            "chunk": 2,
            "action_dim": 14,
            "reward_coef": 1.0,
            "unit_test_reward": reward,
            "initial_image_path": str(tmp_path),
            "enable_kir": False,
            "use_fixed_reset_state_ids": True,
            "group_size": 1,
            "video_cfg": {"save_video": False},
            **overrides,
        }
    )
    env = WorldModelEnv(cfg, num_envs=2, seed_offset=0, total_num_processes=1)
    env.reset()
    return env


class _ScriptedRewardModel(torch.nn.Module):
    """Scores every frame of the n-th scored chunk with ``scores[n]``."""

    def __init__(self, scores):
        super().__init__()
        self.scores = list(scores)
        self.calls = 0

    def predict_rew(self, frames):
        self.calls += 1
        return torch.full((frames.shape[0],), self.scores.pop(0), device=frames.device)


class _ScriptedRewardBackend(_BlankFrameBackend):
    @staticmethod
    def load_reward_model(cfg):
        return _ScriptedRewardModel(cfg.unit_test_scores)


def test_world_model_env_episode_reward_pays_the_window_peak_at_the_limit(
    tmp_path, monkeypatch
):
    monkeypatch.setitem(
        registry._REGISTRY, "unit_test_scripted", _ScriptedRewardBackend
    )
    # Episodes are two chunks of two frames; frames 1-2 precede reward_first_frame,
    # so the first chunk of each episode is not scored at all.
    env = _blank_world_model_env(
        tmp_path,
        monkeypatch,
        reward=0.0,
        backend="unit_test_scripted",
        unit_test_scores=[1.0, 0.5],
        reward_mode="episode_window_max",
        reward_first_frame=3,
        terminate_at_max_episode_steps=True,
    )
    actions = torch.zeros(2, 2, 14)

    rewards = [env.chunk_step(actions)[1] for _ in range(4)]

    assert env.reward_model.calls == 2
    assert not rewards[0].any()
    assert rewards[1][:, -1].eq(1).all() and not rewards[1][:, :-1].any()
    # The previous episode's peak does not carry over.
    assert not rewards[2].any() and not rewards[3].any()


def test_world_model_env_echoes_the_last_command_as_state(tmp_path, monkeypatch):
    rest = [0.0] * 6 + [1.0] + [0.0] * 6 + [1.0]
    env = _blank_world_model_env(
        tmp_path,
        monkeypatch,
        reward=0.0,
        seed=11,
        state_from_last_action=True,
        rest_action=rest,
    )
    assert env.backend.last_seeds == [11, 11]
    rest_states = torch.tensor([rest, rest])
    actions = torch.arange(2 * 2 * 14, dtype=torch.float32).reshape(2, 2, 14)

    obs, _ = env.reset()
    assert torch.equal(obs["states"].cpu(), rest_states)

    obs_list, *_ = env.chunk_step(actions)
    assert torch.equal(obs_list[0]["states"].cpu(), actions[:, -1])

    # The episode limit restarts both slots at the rest pose.
    obs_list, _, _, _, infos = env.chunk_step(actions + 1)
    assert torch.equal(obs_list[0]["states"].cpu(), rest_states)
    assert torch.equal(
        infos[0]["final_observation"]["states"].cpu(), actions[:, -1] + 1
    )


class _RecordingBwmPipeline:
    torch_dtype = torch.float32

    def __init__(self, image_size):
        self.image_size = image_size
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return torch.full((1, 3, 61, *self.image_size), float(len(self.calls)))


class _HalfActionBridge:
    def __init__(self, **kwargs):
        pass

    def __call__(self, joint14):
        return np.asarray(joint14, dtype=np.float32) * 0.5


def test_bwm_history_condition_noises_all_but_the_reset_frame():
    from rlinf.envs.sim.world_model.backend import bwm

    first = torch.ones(1, 2, 3, 2, 2)

    def condition(noise, seed=5):
        latents = torch.zeros(1, 2, 5, 2, 2)
        inputs = {"first_frame_latents": first, "latents": latents, "seed": seed}
        cond, history_t = bwm._history_condition_latents(
            None, inputs, use_history_condition_noise_in_inference=noise
        )
        assert history_t == 3
        assert torch.equal(latents[:, :, :3], cond)
        assert latents[:, :, 3:].eq(0).all()
        return cond

    assert torch.equal(condition(noise=False), first)
    noised = condition(noise=True)
    assert torch.equal(noised[:, :, 0], first[:, :, 0])
    assert not torch.equal(noised[:, :, 1:], first[:, :, 1:])
    assert torch.equal(noised, condition(noise=True))
    assert not torch.equal(noised, condition(noise=True, seed=6))


def test_bwm_backend_rolls_its_condition_window(monkeypatch):
    from rlinf.envs.sim.world_model.backend import bwm

    pipe = _RecordingBwmPipeline((4, 6))
    monkeypatch.setattr(bwm, "RobotwinActionBridge", _HalfActionBridge)
    monkeypatch.setattr(bwm.BwmBackend, "_build_pipeline", lambda self: pipe)
    cfg = OmegaConf.create(
        {
            "chunk": 50,
            "condition_frame_length": 9,
            "image_size": [4, 6],
            "num_inference_steps": 2,
            "action_dim": 14,
            "rest_action": [0.0] * 14,
            "action_bridge": {
                "urdf_path": "",
                "srdf_path": "",
                "stat_path": "",
                "robot_pose": [0.0] * 7,
            },
        }
    )
    backend = bwm.BwmBackend(cfg, torch.device("cpu"))
    reset_window = [torch.full((3, 1, 4, 6), -1.0)] * 9
    backend.open_session([0], [reset_window], torch.zeros(1, 9, 14), seeds=[7])

    frames = backend.generate([0], torch.ones(1, 50, 14))
    backend.generate([0], torch.full((1, 50, 14), 2.0))

    assert frames.shape == (1, 3, 50, 4, 6)
    first, second = pipe.calls
    assert (first["seed"], second["seed"]) == (7, 8)
    # Bridged history (rest pose), the chunk, then its last command held twice.
    assert first["action"][0, :9].eq(0.0).all()
    assert first["action"][0, 9:].eq(0.5).all()
    # The reset frame stays in slot 0; the last 8 generated frames and poses roll in.
    assert second["input_video"][0, :, 0].eq(-1.0).all()
    assert second["input_video"][0, :, 1:].eq(1.0).all()
    assert second["action"][0, 0].eq(0.0).all()
    assert second["action"][0, 1:9].eq(0.5).all()
    assert second["action"][0, 9:].eq(1.0).all()


class _RecordingPhyAIEngine:
    def __init__(self, chunk: int, condition_frame_length: int, image_size):
        self.chunk = chunk
        self.num_frames = condition_frame_length + chunk
        self.image_size = image_size
        self.entry = self
        self.moves = []
        self.requests = []

    def step(self, request):
        self.requests.append(request)
        if not isinstance(request, dict):
            request = vars(request)
        batch = request["condition_frames"].shape[0]
        fill_u8 = 255 if len(self.requests) == 1 else 128
        fill_f32 = 1.0 if len(self.requests) == 1 else 0.0
        return {
            "video_uint8": torch.full(
                (batch, 3, self.num_frames, *self.image_size),
                fill_u8,
                dtype=torch.uint8,
            ),
            "new_frames": torch.full(
                (batch, 3, self.chunk, *self.image_size),
                fill_f32,
                dtype=torch.float32,
            ),
        }

    def offload(self):
        self.moves.append("offload")

    def onload(self):
        self.moves.append("onload")


@pytest.fixture
def wan_cfg():
    return OmegaConf.create(
        {
            "chunk": 8,
            "condition_frame_length": 5,
            "num_frames": 13,
            "image_size": [4, 6],
            "num_inference_steps": 5,
        }
    )


@pytest.mark.parametrize("engine", [None, "diffsynth"])
def test_wan_defaults_to_diffsynth(monkeypatch, wan_cfg, engine):
    from PIL import Image

    from rlinf.envs.sim.world_model.backend import wan_diffsynth

    calls = []

    def pipeline(**kwargs):
        calls.append(kwargs)
        return [[Image.new("RGB", (6, 4), "white")] * 13]

    monkeypatch.setattr(
        wan_diffsynth.DiffSynthEngine, "_build_pipeline", lambda self: pipeline
    )
    if engine is not None:
        wan_cfg.engine = engine
    backend = registry.get_backend("wan")(wan_cfg, torch.device("cpu"))
    backend.open_session(
        [0], [[torch.full((3, 1, 4, 6), -1.0)] * 5], torch.zeros(1, 5, 7), seeds=[42]
    )
    frames = backend.generate([0], torch.ones(1, 8, 7))
    backend.generate([0], torch.zeros(1, 8, 7))
    assert frames.shape == (1, 3, 8, 4, 6)
    assert frames.eq(1).all()
    assert calls[1]["seed"] == 42
    assert calls[1]["input_image"][0].getpixel((0, 0)) == (0, 0, 0)
    assert calls[1]["input_image4"][0][0].getpixel((0, 0)) == (255, 255, 255)
    assert calls[1]["action"][0, 1:5].eq(1).all()
    backend.close_session([0])
    with pytest.raises(RuntimeError, match="without a session"):
        backend.generate([0], torch.ones(1, 8, 7))


def test_wan_rejects_unknown_engine(wan_cfg):
    wan_cfg.engine = "invalid"
    with pytest.raises(ValueError, match="invalid"):
        registry.get_backend("wan")(wan_cfg, torch.device("cpu"))


@pytest.fixture
def phyai_wan(monkeypatch, wan_cfg):
    from rlinf.envs.sim.world_model.backend import wan_phyai

    assert registry.get_backend_name("phyai_wan") is None
    engine = _RecordingPhyAIEngine(chunk=8, condition_frame_length=5, image_size=(4, 6))
    monkeypatch.setattr(wan_phyai.PhyAIEngine, "_build_engine", lambda self: engine)
    wan_cfg.engine = "phyai"
    return registry.get_backend("wan")(wan_cfg, torch.device("cpu")), engine


def test_wan_phyai_rolls_its_condition_window(monkeypatch, phyai_wan):
    monkeypatch.setitem(
        sys.modules,
        "phyai.models.wan22_wm.requests_wan22_wm",
        SimpleNamespace(Wan22WMRequest=dict),
    )
    backend, engine = phyai_wan
    reset_window = [torch.full((3, 1, 4, 6), -1.0)] * 5
    backend.open_session([0], [reset_window], torch.zeros(1, 5, 7), seeds=[42])

    frames = backend.generate([0], torch.ones(1, 8, 7))
    backend.offload()
    backend.offload()
    backend.generate([0], torch.full((1, 8, 7), 2.0))
    backend.onload()
    assert engine.moves == ["offload", "onload"]

    assert frames.shape == (1, 3, 8, 4, 6)
    first, second = engine.requests
    assert (first["seed"], second["seed"]) == (42, 42)
    assert first["action"][0, :5].eq(0.0).all()
    assert first["action"][0, 5:].eq(1.0).all()
    # Slot 0 keeps the reference frame (0 uint8); slots 1..4 roll in the last 4 uint8 frames.
    assert second["condition_frames"][0, :, 0].eq(0).all()
    assert second["condition_frames"][0, :, 1:].eq(255).all()
    assert second["action"][0, 0].eq(0.0).all()
    assert second["action"][0, 1:5].eq(1.0).all()
    assert second["action"][0, 5:].eq(2.0).all()


def test_wan_phyai_isolates_init(monkeypatch):
    from rlinf.envs.sim.world_model.backend import wan_phyai

    monkeypatch.setenv("WORLD_SIZE", "4")
    with wan_phyai._isolated_single_rank_engine_init():
        assert "WORLD_SIZE" not in os.environ
        torch.set_default_dtype(torch.bfloat16)
        torch.set_grad_enabled(False)
    assert os.environ["WORLD_SIZE"] == "4"
    assert torch.get_default_dtype() == torch.float32
    assert torch.is_grad_enabled()


def test_wan_phyai_builds_phyai_requests(phyai_wan):
    requests_wan22_wm = pytest.importorskip("phyai.models.wan22_wm.requests_wan22_wm")
    backend, engine = phyai_wan
    backend.open_session(
        [0, 1],
        [[torch.zeros(3, 1, 4, 6)] * 5] * 2,
        torch.zeros(2, 5, 7),
        seeds=[3, 3],
    )

    backend.generate([0, 1], torch.ones(2, 8, 7))

    (request,) = engine.requests
    assert isinstance(request, requests_wan22_wm.Wan22WMRequest)
    assert request.condition_frames.dtype == torch.uint8
    assert request.condition_frames.shape == (2, 3, 5, 4, 6)
    assert request.action.shape == (2, 13, 7)
    assert (request.num_frames, request.num_inference_steps, request.seed) == (13, 5, 3)
    assert request.decode_video and request.quantize_uint8
