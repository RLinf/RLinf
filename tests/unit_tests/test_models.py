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

"""Model registration, embeddings, inference adapters, and reward helpers."""

from __future__ import annotations

import asyncio
import copy
import importlib.util
import inspect
import json
import logging
import math
import os
import pickle
import random
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from safetensors.torch import load_file, save_file

from rlinf.algorithms.losses import compute_ppo_critic_loss
from rlinf.algorithms.prefix_off_policy import build_prefix_off_policy_algorithm
from rlinf.algorithms.refl_scorers import build_refl_scorer, register_refl_scorer
from rlinf.config import SupportedModel, validate_embodied_cfg
from rlinf.envs import ActionContext
from rlinf.envs.sim.libero.libero_env import LiberoEnv
from rlinf.hybrid_engines.fsdp.utils import get_fsdp_wrap_policy
from rlinf.models import get_model, register_model
from rlinf.models.embodiment.base_policy import BasePolicy, ForwardType
from rlinf.models.embodiment.mlp_policy.prefix_mlp_policy import PrefixPolicy
from rlinf.models.embodiment.modules.rlt_token_transformer import (
    RLTTokenTransformer,
)
from rlinf.models.embodiment.openpi.apxinf_adapter import (
    OpenPIApxInfAdapter,
    _active_token_ids,
)
from rlinf.models.embodiment.openpi.modules.model import (
    IMAGE_KEYS,
    Observation,
    preprocess_observation,
)
from rlinf.models.embodiment.openpi.modules.siglip import (
    Encoder,
    Encoder1DBlock,
    SigLIPViT,
)
from rlinf.models.embodiment.openpi.rlt_config import OpenPiPytorchRLTConfig
from rlinf.models.embodiment.openwam.checkpoint import (
    _checkpoint_with_encoder_override,
)
from rlinf.models.embodiment.openwam.openwam_policy import OpenWAMPolicy
from rlinf.models.embodiment.openwam.processing import (
    _batch_value,
    _infer_batch_size,
    _libero_state_to_eef10,
    _to_pil,
)
from rlinf.models.embodiment.prefix_features import (
    PREFIX_OBS_KEYS,
    PrefixFeatureModel,
    extract_prefix_obs,
    pool_prefix,
)
from rlinf.scheduler import Worker
from rlinf.utils import http_client as http_client_module
from rlinf.utils.env_helpers import HistoryManager
from rlinf.utils.env_helpers.delay_sampler import (
    ConstantDelaySampler,
    DelaySampler,
    ExponentialDelaySampler,
    GaussianDelaySampler,
    UniformDelaySampler,
)
from rlinf.workers.rollout.embodied_http_worker import EmbodiedRolloutRouterWorker
from rlinf.workers.rollout.phyai import phyai_rollout_worker
from rlinf.workers.rollout.phyai.phyai_rollout_worker import PhyAIRolloutWorker
from toolkits.openwam.export_checkpoint import (
    export_checkpoint,
    infer_step,
)


@pytest.mark.parametrize("layout", ["hwc", "chw"])
def test_evo_device_preprocessing_preserves_per_frame_ranges_and_clipping(layout):
    from rlinf.models.embodiment.evo1.utils.data_pipeline import build_evo1_inputs

    images = np.zeros((2, 8, 10, 3), dtype=np.float32)
    images[0] = np.linspace(-0.5, 1.0, images[0].size).reshape(images[0].shape)
    images[1] = np.linspace(-10, 300, images[1].size).reshape(images[1].shape)
    if layout == "chw":
        images = images.transpose(0, 3, 1, 2)
    observation = {"main_images": images, "task_descriptions": ["pick", "place"]}
    host = build_evo1_inputs(observation, image_size=6)
    device = build_evo1_inputs(observation, image_size=6, device="cpu")
    for host_views, device_views in zip(host[0], device[0]):
        for expected, actual in zip(host_views, device_views):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(device[1], host[1])
    assert device[2] == host[2]


def test_openpi_fused_attention_preserves_fully_masked_query_rows(monkeypatch):
    import rlinf.models.embodiment.openpi.modules.utils as openpi_utils
    from rlinf.models.embodiment.openpi.modules.gemma import Attention

    monkeypatch.setattr(openpi_utils, "_torch_compile_enabled", False)
    monkeypatch.setattr(
        openpi_utils,
        "_sdpa_attention_enabled",
        openpi_utils._sdpa_attention_enabled,
    )
    config = SimpleNamespace(
        width=16, num_heads=4, num_kv_heads=2, head_dim=4, lora_configs={}
    )
    model = Attention([config])
    inputs = [torch.randn(2, 4, 16)]
    positions = torch.arange(4).repeat(2, 1)
    mask = torch.ones(2, 1, 4, 4, dtype=torch.bool).tril()
    mask[:, :, 0] = False
    for updated in (False, True):
        if updated:
            with torch.no_grad():
                model.v_proj[0].weight.add_(0.1)
        openpi_utils.set_sdpa_attention(False)
        eager_in = inputs[0].detach().clone().requires_grad_(True)
        expected, _ = model([eager_in], positions, mask)
        expected[0].sum().backward()

        openpi_utils.set_sdpa_attention(True)
        fused_in = inputs[0].detach().clone().requires_grad_(True)
        actual, _ = model([fused_in], positions, mask)
        actual[0].sum().backward()

        torch.testing.assert_close(actual[0], expected[0], rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(fused_in.grad, eager_in.grad, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("aspect_ratio", ["pad", "square"])
@pytest.mark.parametrize("policy_kind", ["dm0", "pi0"])
def test_dm0_tensor_images_match_native_padding_and_view_masks(
    aspect_ratio, policy_kind
):
    pytest.importorskip("dexbotic")
    from PIL import Image
    from transformers import SiglipImageProcessor

    from rlinf.models.embodiment.dexbotic_dm0.dm0_policy import (
        DexboticDM0ForRLActionPrediction,
    )
    from rlinf.models.embodiment.dexbotic_pi.dexbotic_pi_policy import (
        DexboticPi0ForRLActionPrediction,
    )

    cls = (
        DexboticDM0ForRLActionPrediction
        if policy_kind == "dm0"
        else DexboticPi0ForRLActionPrediction
    )
    model = cls.__new__(cls)
    torch.nn.Module.__init__(model)
    model.anchor = torch.nn.Parameter(torch.zeros(()))
    model.config = SimpleNamespace(image_aspect_ratio=aspect_ratio)
    model.model = SimpleNamespace(
        mm_vision_module=SimpleNamespace(
            image_processor=SiglipImageProcessor(size={"height": 6, "width": 6})
        )
    )
    images = torch.full((2, 4, 6, 3), 31, dtype=torch.uint8)
    expected = model.process_images(
        [Image.fromarray(frame.numpy()) for frame in images]
    )
    for raw in (images, images.numpy()):
        actual, masks = model._process_images_for_training(
            raw, None, torch.device("cpu")
        )
        torch.testing.assert_close(actual[:, 0], expected, rtol=0, atol=1e-6)
        assert masks.tolist() == [[True, False, False], [True, False, False]]
        assert not torch.count_nonzero(actual[:, 1:])


@pytest.mark.parametrize("precision", [None, "bf16"])
def test_dexbotic_configured_precision_supports_actions_and_training(
    precision, monkeypatch
):
    source = os.environ.get("RLINF_DEXBOTIC_TEST_OBSERVATIONS")
    if source is None:
        pytest.skip("Dexbotic checkpoint and captured observations required")
    pytest.importorskip("dexbotic")
    if Worker.torch_platform is None or not Worker.torch_platform.is_available():
        pytest.skip("Configured accelerator required")
    from hydra import compose, initialize_config_dir

    from rlinf.models import get_model
    from rlinf.utils.cuda_graph import clone_tensor_tree

    repo = Path(__file__).resolve().parents[2]
    monkeypatch.setenv("REPO_PATH", str(repo))
    with initialize_config_dir(
        config_dir=str(repo / "tests/e2e_tests/embodied"), version_base=None
    ):
        cfg = compose(config_name="libero_spatial_ppo_dexbotic_pi0")
    model_cfg = OmegaConf.merge(cfg.actor.model, cfg.rollout.model)
    model_cfg.precision = precision
    torch.manual_seed(42)
    model = get_model(model_cfg)
    expected_dtype = torch.float32 if precision is None else torch.bfloat16
    assert {parameter.dtype for parameter in model.parameters()} == {expected_dtype}
    with Path(source).open("rb") as stream:
        captured = pickle.load(stream)
    observation = (
        captured["args"][0] if captured["args"] else captured["kwargs"]["env_obs"]
    )
    source_batch = len(observation["task_descriptions"])

    def select(value):
        if isinstance(value, (torch.Tensor, np.ndarray)):
            return value[:2] if value.ndim and value.shape[0] == source_batch else value
        if isinstance(value, dict):
            return {key: select(item) for key, item in value.items()}
        if isinstance(value, list) and len(value) == source_batch:
            return value[:2]
        return value

    model.eval()
    actions, rollout = model.predict_action_batch(select(observation), mode="train")
    assert torch.isfinite(torch.as_tensor(actions)).all()
    model.train()
    model.zero_grad(set_to_none=True)
    output = model.default_forward(
        data=clone_tensor_tree(rollout["forward_inputs"]), compute_values=True
    )
    assert all(torch.isfinite(value).all() for value in output.values())
    weights = torch.linspace(
        -1, 1, output["logprobs"].numel(), device=output["logprobs"].device
    ).reshape_as(output["logprobs"])
    loss = (output["logprobs"].float() * weights).mean()
    loss = loss + output["values"].float().square().mean()
    loss.backward()
    gradients = [
        parameter.grad for parameter in model.parameters() if parameter.grad is not None
    ]
    assert gradients and all(torch.isfinite(gradient).all() for gradient in gradients)
    assert any(torch.count_nonzero(gradient).item() for gradient in gradients)


@pytest.mark.parametrize("mode", ["train", "eval"])
@pytest.mark.parametrize("joint", [False, True])
@pytest.mark.parametrize("ignore_last", [False, True])
@pytest.mark.parametrize("steps", [1, 4])
def test_evo_denoising_preserves_random_draws_masks_and_replay(
    monkeypatch, mode, joint, ignore_last, steps
):
    from rlinf.models.embodiment.evo1 import evo1_rl_head as head_ops

    class ActionHead(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.horizon = 2
            self.per_action_dim = 3
            self.dtype = torch.float32
            self.state_encoder = None
            self.transformer_blocks = torch.nn.ModuleList()
            self.action_projection = torch.nn.Linear(3, 8)
            self.norm_out = torch.nn.LayerNorm(8)
            self.seq_pool_proj = torch.nn.Linear(16, 8)
            self.output_projection = torch.nn.Linear(8, 6)
            self.register_buffer("time_embedding", torch.zeros(1, 1000, 8))

        def time_pos_enc(self, length):
            return self.time_embedding[:, :length]

        def _project_actions(self, actions, embodiment_id):
            return self.action_projection(actions)

        def mlp_head(self, features, embodiment_id):
            return self.output_projection(features)

    head = ActionHead()
    context = torch.zeros(2, 4, 8)
    embodiment = torch.zeros(2, dtype=torch.long)
    mask = torch.ones(2, 2, 3)
    mask[..., -1] = 0
    config = {"joint_logprob": joint, "ignore_last": ignore_last, "noise_level": 0.5}
    selection_rng = random.Random(1234)
    if mode == "eval":
        expected_indices = [-1] * steps
    elif joint:
        expected_indices = list(range(steps))
    else:
        last_step = max(steps - (2 if ignore_last else 1), 0)
        expected_indices = [selection_rng.randint(0, last_step)] * steps
    noise_rng = torch.Generator().manual_seed(1234)
    initial = (torch.rand(2, 2, 3, generator=noise_rng) * 2 - 1) * mask
    for _ in range(steps):
        torch.randn(2, 2, 3, generator=noise_rng)

    def reject_scalar_read(tensor):
        raise AssertionError("Denoising must not read device scalars on the host")

    random.seed(1234)
    torch.manual_seed(1234)
    with monkeypatch.context() as guarded, torch.no_grad():
        guarded.setattr(torch.Tensor, "item", reject_scalar_read)
        actions, chains, indices, logprobs = head_ops.rl_denoise_sample(
            head, context, None, embodiment, mask, steps, config, mode=mode
        )
    assert random.getstate() == selection_rng.getstate()
    assert torch.equal(torch.random.get_rng_state(), noise_rng.get_state())
    torch.testing.assert_close(chains[:, 0], initial, rtol=0, atol=0)
    torch.testing.assert_close(actions, chains[:, -1], rtol=0, atol=0)
    assert torch.count_nonzero(chains[..., -1]) == 0
    assert indices.tolist() == [expected_indices, expected_indices]
    if mode == "eval":
        assert torch.count_nonzero(logprobs[:, int(joint) :]) == 0
    else:
        replay = head_ops.rl_replay_logprob(
            head, context, None, embodiment, mask, chains, indices, steps, config
        )
        if joint:
            expected = logprobs
        else:
            selected = indices[:, :1, None, None].expand(-1, 1, 2, 3)
            expected = logprobs.gather(1, selected)
        torch.testing.assert_close(replay, expected, rtol=0, atol=0)
        replay.mean().backward()
        assert torch.isfinite(head.output_projection.weight.grad).all()


def test_evo_vision_attention_chunking_is_inert_off_npu(monkeypatch):
    from rlinf.models.embodiment.evo1.npu_patches import (
        set_vision_attention_batch_size,
    )
    from rlinf.scheduler import AcceleratorType

    monkeypatch.setattr(Worker, "accelerator_type", AcceleratorType.NV_GPU)
    vision = torch.nn.Linear(4, 8)
    images = torch.randn(2, 4)
    reference = vision(images)
    assert set_vision_attention_batch_size(vision, 8) == 0
    torch.testing.assert_close(vision(images), reference, rtol=0, atol=0)


def test_evo_mask_padded_language_attention_zeros_masked_query_rows():
    from rlinf.models.embodiment.evo1.npu_patches import (
        mask_padded_language_attention,
    )

    class Qwen2Attention(torch.nn.Module):
        def forward(
            self, hidden_states, position_embeddings, attention_mask=None, **kwargs
        ):
            return hidden_states + 1.0, None

    class DummyLM(torch.nn.Module):
        def __init__(self, attn_impl: str):
            super().__init__()
            self.config = SimpleNamespace(_attn_implementation=attn_impl)
            self.attn = Qwen2Attention()

    fa2_lm = DummyLM("flash_attention_2")
    assert mask_padded_language_attention(fa2_lm) == 0

    eager_lm = DummyLM("eager")
    assert mask_padded_language_attention(eager_lm) == 1
    hidden = torch.ones(1, 3, 4)
    mask = torch.zeros(1, 1, 3, 3)
    mask[:, :, :, 1] = float("-inf")
    out, _ = eager_lm.attn(hidden, (None, None), attention_mask=mask)
    torch.testing.assert_close(out[:, 0], torch.full((1, 4), 2.0))
    torch.testing.assert_close(out[:, 1], torch.zeros((1, 4)))
    torch.testing.assert_close(out[:, 2], torch.full((1, 4), 2.0))


def test_evo_action_head_graph_capture_failure_falls_back_to_eager(monkeypatch):
    from rlinf.models.embodiment.evo1 import evo1_rl_head as head_ops
    from rlinf.models.embodiment.evo1.evo1_action_model import (
        Evo1ForRLActionPrediction,
    )
    from rlinf.models.embodiment.evo1.utils.normalizer import Normalizer

    class ActionHead(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.horizon = 2
            self.per_action_dim = 3
            self.dtype = torch.float32
            self.state_encoder = None
            self.transformer_blocks = torch.nn.ModuleList()
            self.action_projection = torch.nn.Linear(3, 8)
            self.norm_out = torch.nn.LayerNorm(8)
            self.seq_pool_proj = torch.nn.Linear(16, 8)
            self.output_projection = torch.nn.Linear(8, 6)
            self.register_buffer("time_embedding", torch.zeros(1, 1000, 8))

        def time_pos_enc(self, length):
            return self.time_embedding[:, :length]

        def _project_actions(self, actions, embodiment_id):
            return self.action_projection(actions)

        def mlp_head(self, features, embodiment_id):
            return self.output_projection(features)

    class DummyEvo1(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.action_head = ActionHead()
            self.horizon = 2
            self.per_action_dim = 3

    class FailingGraphManager:
        def __init__(self, device):
            self.device = device
            self.graphs = {}
            self.capture_calls = 0

        def capture(self, spec):
            self.capture_calls += 1
            raise RuntimeError("capture unsupported")

    monkeypatch.setattr(
        "rlinf.models.embodiment.evo1.evo1_action_model.CUDAGraphManager",
        FailingGraphManager,
    )
    evo1 = DummyEvo1()
    normalizer = Normalizer(
        {
            "arm": {
                "ds": {
                    "state": {"min": [-1.0] * 3, "max": [1.0] * 3},
                    "action": {"min": [-1.0] * 3, "max": [1.0] * 3},
                }
            }
        }
    )
    policy = Evo1ForRLActionPrediction(
        evo1,
        normalizer,
        action_dim=3,
        num_action_chunks=2,
        arm_key="arm",
        dataset_key="ds",
    )
    policy.capture_cuda_graph(train_batch_size=2, eval_batch_size=1)

    context = torch.randn(2, 4, 8)
    action_tokens = torch.randn(2, 2, 8)
    time_emb = torch.randn(2, 8)
    embodiment = torch.zeros(2, dtype=torch.long)

    with torch.no_grad():
        expected = head_ops.flow_velocity_from_embeddings(
            evo1.action_head, context, action_tokens, time_emb, embodiment
        )
        first = policy._action_head_forward(
            evo1.action_head, context, action_tokens, time_emb, embodiment
        )
        second = policy._action_head_forward(
            evo1.action_head, context, action_tokens, time_emb, embodiment
        )

    assert policy.cuda_graph_manager.capture_calls == 1
    assert len(policy._failed_graphs) == 1
    torch.testing.assert_close(first, expected, rtol=0, atol=0)
    torch.testing.assert_close(second, expected, rtol=0, atol=0)


def test_evo_chunked_vision_preserves_actions_replay_gradients_and_rng(monkeypatch):
    """Compare the real NPU checkpoint using captured rollout observations."""
    observation_path = os.environ.get("RLINF_EVO_TEST_OBSERVATIONS")
    if not observation_path:
        pytest.skip("Set RLINF_EVO_TEST_OBSERVATIONS to captured Evo observations")
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU required")
    from hydra import compose, initialize_config_dir

    from rlinf.models.embodiment.evo1.npu_patches import (
        set_vision_attention_batch_size,
    )
    from rlinf.scheduler import AcceleratorType
    from rlinf.scheduler.hardware.accelerators.ascend_npu import AscendNPUManager
    from rlinf.utils.cuda_graph import clone_tensor_tree

    repo = Path(__file__).resolve().parents[2]
    monkeypatch.setenv("REPO_PATH", str(repo))
    with initialize_config_dir(
        config_dir=str(repo / "tests/e2e_tests/embodied"), version_base=None
    ):
        cfg = compose(config_name="libero_spatial_grpo_evo1")
    if not Path(cfg.actor.model.model_path).is_dir():
        pytest.skip("Evo checkpoint required")
    torch.npu.set_device(0)
    monkeypatch.setattr(Worker, "torch_device_type", "npu")
    monkeypatch.setattr(Worker, "torch_platform", torch.npu)
    monkeypatch.setattr(Worker, "accelerator_type", AcceleratorType.NPU)
    AscendNPUManager.setup_worker_torch()
    cfg.actor.model.evo1.vision_attention_batch_size = 8
    model = get_model(OmegaConf.merge(cfg.actor.model, cfg.rollout.model))
    vision = model.evo1.embedder.model.vision_model
    attention_layers = set_vision_attention_batch_size(vision, 8)
    assert attention_layers > 0
    with Path(observation_path).open("rb") as stream:
        captured = pickle.load(stream)
    observation = (
        captured["args"][0] if captured["args"] else captured["kwargs"]["env_obs"]
    )
    assert observation["main_images"].shape[0] >= 8
    for updated, batch in ((False, 2), (True, 2), (False, 8)):
        if updated:
            with torch.no_grad():
                model.evo1.action_head.mlp_head.fc2.linear.bias[0].add_(0.5)
        predictions, replay, gradients, rng = [], [], [], []
        for size in (0, 8):
            assert set_vision_attention_batch_size(vision, size) == (
                attention_layers if size else 0
            )
            model.eval()
            random.seed(1234)
            torch.manual_seed(1234)
            obs = {
                key: value[:batch].clone()
                if torch.is_tensor(value)
                else value[:batch].copy()
                if isinstance(value, np.ndarray)
                else value[:batch]
                if isinstance(value, list)
                else value
                for key, value in observation.items()
            }
            predictions.append(model.predict_action_batch(obs, mode="train"))
            rng.append((random.getstate(), torch.npu.get_rng_state()))
            model.zero_grad(set_to_none=True)
            output = model.default_forward(
                forward_inputs=clone_tensor_tree(predictions[0][1]["forward_inputs"])
            )["logprobs"]
            replay.append(output.detach().clone())
            output.float().mean().backward()
            gradients.append(
                {
                    name: parameter.grad.detach().clone()
                    for name, parameter in model.evo1.action_head.named_parameters()
                    if parameter.grad is not None
                }
            )
        assert gradients[0] and gradients[0].keys() == gradients[1].keys()
        torch.testing.assert_close(
            torch.as_tensor(predictions[1][0]),
            torch.as_tensor(predictions[0][0]),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(replay[1], replay[0], rtol=0, atol=0)
        torch.testing.assert_close(
            predictions[1][1]["prev_logprobs"],
            predictions[0][1]["prev_logprobs"],
            rtol=0,
            atol=0,
        )
        for name, reference in gradients[0].items():
            torch.testing.assert_close(gradients[1][name], reference, rtol=0, atol=0)
            assert torch.isfinite(reference).all()
        assert any(torch.count_nonzero(value).item() for value in gradients[0].values())
        assert rng[0][0] == rng[1][0]
        assert torch.equal(rng[0][1], rng[1][1])


def test_evo_rollout_graph_preserves_actions_replay_and_weight_updates(monkeypatch):
    """Run the real checkpoint with observations in RLINF_EVO_TEST_OBSERVATIONS."""
    from hydra import compose, initialize_config_dir

    observation_path = os.environ.get("RLINF_EVO_TEST_OBSERVATIONS")
    if not observation_path:
        pytest.skip("Set RLINF_EVO_TEST_OBSERVATIONS to captured Evo observations")
    repo = Path(__file__).resolve().parents[2]
    monkeypatch.setenv("REPO_PATH", str(repo))
    with initialize_config_dir(
        config_dir=str(repo / "tests/e2e_tests/embodied"), version_base=None
    ):
        cfg = compose(config_name="libero_spatial_grpo_evo1")
    if not Path(cfg.actor.model.model_path).is_dir():
        pytest.skip("Evo checkpoint required")
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        pass
    from rlinf.scheduler import AcceleratorType

    if hasattr(torch, "npu") and torch.npu.is_available():
        from rlinf.scheduler.hardware.accelerators.ascend_npu import AscendNPUManager

        device, platform, accelerator = "npu", torch.npu, AcceleratorType.NPU
        AscendNPUManager.setup_worker_torch()
    elif torch.cuda.is_available():
        device, platform, accelerator = "cuda", torch.cuda, AcceleratorType.NV_GPU
    else:
        pytest.skip("CUDA or Ascend graph support required")
    platform.set_device(0)
    monkeypatch.setattr(Worker, "torch_device_type", device)
    monkeypatch.setattr(Worker, "torch_platform", platform)
    monkeypatch.setattr(Worker, "accelerator_type", accelerator)
    model = get_model(OmegaConf.merge(cfg.actor.model, cfg.rollout.model))
    model.eval()
    with Path(observation_path).open("rb") as stream:
        captured = pickle.load(stream)
    observation = (
        captured["args"][0] if captured["args"] else captured["kwargs"]["env_obs"]
    )
    previous_actions = None
    try:
        for updated, batch in ((False, 2), (True, 2), (False, 1)):
            existing_graph_prediction = None
            if updated:
                with torch.no_grad():
                    model.evo1.action_head.mlp_head.fc2.linear.bias[0].add_(0.5)
                random.seed(1234)
                torch.manual_seed(1234)
                obs = {
                    key: value[:batch].clone()
                    if torch.is_tensor(value)
                    else value[:batch]
                    if isinstance(value, list)
                    else value
                    for key, value in observation.items()
                }
                existing_graph_prediction = model.predict_action_batch(
                    obs, mode="train"
                )
            predictions, rng_states, gradients = [], [], []
            for use_graph in (False, True):
                model.release_cuda_graph()
                if use_graph:
                    model.capture_cuda_graph(train_batch_size=batch, eval_batch_size=1)
                random.seed(1234)
                torch.manual_seed(1234)
                obs = {
                    key: value[:batch].clone()
                    if torch.is_tensor(value)
                    else value[:batch]
                    if isinstance(value, list)
                    else value
                    for key, value in observation.items()
                }
                predictions.append(model.predict_action_batch(obs, mode="train"))
                rng_states.append((random.getstate(), platform.get_rng_state()))
                model.zero_grad(set_to_none=True)
                output = model.default_forward(
                    forward_inputs=predictions[-1][1]["forward_inputs"]
                )["logprobs"]
                output.float().mean().backward()
                gradients.append(
                    model.evo1.action_head.seq_pool_proj.weight.grad.clone()
                )
            assert model.is_cuda_graph_enabled()
            torch.testing.assert_close(
                torch.as_tensor(predictions[1][0]),
                torch.as_tensor(predictions[0][0]),
                rtol=0,
                atol=0,
            )
            for name in ("chains", "denoise_inds"):
                torch.testing.assert_close(
                    predictions[1][1]["forward_inputs"][name],
                    predictions[0][1]["forward_inputs"][name],
                    rtol=0,
                    atol=0,
                )
            torch.testing.assert_close(
                predictions[1][1]["prev_logprobs"],
                predictions[0][1]["prev_logprobs"],
                rtol=0,
                atol=0,
            )
            torch.testing.assert_close(gradients[1], gradients[0], rtol=0, atol=0)
            assert torch.isfinite(gradients[1]).all()
            assert rng_states[0][0] == rng_states[1][0]
            assert torch.equal(rng_states[0][1], rng_states[1][1])
            if updated:
                torch.testing.assert_close(
                    torch.as_tensor(existing_graph_prediction[0]),
                    torch.as_tensor(predictions[0][0]),
                    rtol=0,
                    atol=0,
                )
                assert not np.array_equal(predictions[1][0], previous_actions)
            previous_actions = predictions[1][0]
    finally:
        model.release_cuda_graph()
        model.release_cuda_graph()
    assert not model.is_cuda_graph_enabled()


@pytest.mark.parametrize("device", ["cpu", "npu"])
def test_qwen_npu_attention_preserves_masks_cache_gradients_and_weight_updates(
    monkeypatch, device
):
    import copy

    if device == "npu":
        pytest.importorskip("torch_npu")
        if not torch.npu.is_available():
            pytest.skip("Ascend NPU required")
    vendor = pytest.importorskip("transformers.models.qwen2_5_vl.modeling_qwen2_5_vl")
    if not hasattr(vendor, "Qwen2_5_VLTextModel") or not hasattr(
        vendor.Qwen2_5_VLTextModel, "set_attn_implementation"
    ):
        pytest.skip("Transformers Qwen2.5-VL text attention interface required")
    from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import (
        Qwen2_5_VLTextConfig,
    )

    from rlinf.models.embodiment.qwen_vl.npu_attention import (
        enable_qwen_vl_npu_attention,
    )
    from rlinf.scheduler import AcceleratorType

    monkeypatch.setattr(Worker, "accelerator_type", AcceleratorType.NPU)
    torch.manual_seed(1234)
    config = Qwen2_5_VLTextConfig(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        rope_scaling={"rope_type": "default", "mrope_section": [4, 6, 6]},
    )
    config._attn_implementation = "sdpa"
    dtype = torch.bfloat16 if device == "npu" else torch.float32
    reference = vendor.Qwen2_5_VLTextModel(config).to(device=device, dtype=dtype).eval()
    candidate = copy.deepcopy(reference)
    precise = (
        copy.deepcopy(reference).to(device="cpu", dtype=torch.float32)
        if device == "npu"
        else None
    )
    parameters = list(candidate.parameters())
    assert enable_qwen_vl_npu_attention(candidate)
    assert all(a is b for a, b in zip(parameters, candidate.parameters()))
    assert candidate.state_dict().keys() == reference.state_dict().keys()
    ids = torch.randint(1, 128, (2, 32), device=device)
    upstream = torch.randn(2, 32, 128, device=device) / (2 * 32 * 128)
    rtol, atol = (0.03, 0.01) if device == "npu" else (1e-5, 1e-6)

    for updated in (False, True):
        if updated:
            with torch.no_grad():
                reference.layers[0].self_attn.q_proj.weight.add_(0.001)
            candidate.load_state_dict(reference.state_dict())
            if precise is not None:
                precise.load_state_dict(reference.state_dict())
        for padded in (False, True):
            mask = torch.ones_like(ids)
            if padded:
                mask[1, :4] = 0
            outputs = []
            models = (
                (reference, candidate)
                if precise is None
                else (reference, candidate, precise)
            )
            for model in models:
                model_device = next(model.parameters()).device
                model.zero_grad(set_to_none=True)
                output = model(
                    input_ids=ids.to(model_device),
                    attention_mask=mask.to(model_device),
                    use_cache=False,
                ).last_hidden_state
                # Padding is excluded from the action loss. Fully masked rows
                # have different SDPA behavior across CPU and NPU backends.
                (
                    output.float()
                    * upstream.to(model_device)
                    * mask.to(model_device).unsqueeze(-1)
                ).sum().backward()
                outputs.append(output)
            torch.testing.assert_close(outputs[1], outputs[0], rtol=rtol, atol=atol)
            if precise is None:
                for expected, actual in zip(
                    reference.parameters(), candidate.parameters()
                ):
                    torch.testing.assert_close(
                        actual.grad, expected.grad, rtol=rtol, atol=1e-6
                    )
            else:
                # BF16 reductions can disagree elementwise near zero. Compare
                # both paths with an independent FP32 gradient instead.
                for expected, original, actual in zip(
                    precise.parameters(), reference.parameters(), candidate.parameters()
                ):
                    torch.testing.assert_close(
                        actual.grad, original.grad, rtol=0, atol=0
                    )
                    expected_grad = expected.grad
                    denominator = expected_grad.norm().clamp_min(1e-30)
                    original_error = (
                        original.grad.float().cpu() - expected_grad
                    ).norm() / denominator
                    actual_error = (
                        actual.grad.float().cpu() - expected_grad
                    ).norm() / denominator
                    assert torch.isfinite(actual.grad).all()
                    assert actual_error < 0.03
                    assert actual_error <= original_error * 1.25 + 0.002
        with torch.no_grad():
            decoded = []
            for model in (reference, candidate):
                first = model(input_ids=ids, use_cache=True)
                decoded.append(
                    model(
                        input_ids=ids[:, :2],
                        past_key_values=first.past_key_values,
                        use_cache=True,
                    ).last_hidden_state
                )
            torch.testing.assert_close(decoded[1], decoded[0], rtol=rtol, atol=atol)
            modified = ids.clone()
            modified[:, -1] = (modified[:, -1] + 1) % 128
            original = candidate(input_ids=ids, use_cache=False).last_hidden_state
            changed = candidate(input_ids=modified, use_cache=False).last_hidden_state
            torch.testing.assert_close(
                changed[:, :-1], original[:, :-1], rtol=0, atol=0
            )


def test_qwen_npu_attention_preserves_vision_windows_and_weight_updates(monkeypatch):
    import copy

    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU required")
    vendor = pytest.importorskip("transformers.models.qwen2_5_vl.modeling_qwen2_5_vl")
    if not hasattr(vendor, "Qwen2_5_VLTextModel") or not hasattr(
        vendor.Qwen2_5_VLModel, "set_attn_implementation"
    ):
        pytest.skip("Transformers Qwen2.5-VL attention interface required")
    from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLConfig

    from rlinf.models.embodiment.qwen_vl.linear_patch_embed import (
        patch_vision_patch_embed,
    )
    from rlinf.models.embodiment.qwen_vl.npu_attention import (
        enable_qwen_vl_npu_attention,
    )
    from rlinf.scheduler import AcceleratorType

    monkeypatch.setattr(Worker, "accelerator_type", AcceleratorType.NPU)
    torch.manual_seed(1234)
    config = Qwen2_5_VLConfig(
        text_config={
            "vocab_size": 128,
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "rope_scaling": {"rope_type": "default", "mrope_section": [4, 6, 6]},
        },
        vision_config={
            "depth": 2,
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_heads": 4,
            "patch_size": 2,
            "temporal_patch_size": 1,
            "spatial_merge_size": 2,
            "window_size": 8,
            "out_hidden_size": 128,
            "fullatt_block_indexes": [1],
        },
    )
    config._attn_implementation = "sdpa"
    reference = (
        vendor.Qwen2_5_VLModel(config).to(device="npu", dtype=torch.bfloat16).eval()
    )
    patch_vision_patch_embed(reference)
    candidate = copy.deepcopy(reference)
    parameters = list(candidate.parameters())
    assert enable_qwen_vl_npu_attention(candidate)
    assert all(a is b for a, b in zip(parameters, candidate.parameters()))
    assert candidate.state_dict().keys() == reference.state_dict().keys()
    pixels = torch.randn(80, 12, device="npu", dtype=torch.bfloat16)
    grid = torch.tensor([[1, 8, 8], [1, 4, 4]], device="npu")
    upstream = torch.randn(20, 128, device="npu") / (20 * 128)
    for updated in (False, True):
        if updated:
            with torch.no_grad():
                reference.visual.blocks[0].attn.qkv.weight.add_(0.001)
            candidate.load_state_dict(reference.state_dict())
        outputs = []
        for model in (reference, candidate):
            model.zero_grad(set_to_none=True)
            output = model.visual(pixels, grid_thw=grid)
            (output.float() * upstream).sum().backward()
            outputs.append(output)
        torch.testing.assert_close(outputs[1], outputs[0], rtol=0.01, atol=0.001)
        for expected, actual in zip(
            reference.visual.parameters(), candidate.visual.parameters()
        ):
            error = (actual.grad.float() - expected.grad.float()).norm()
            assert torch.isfinite(actual.grad).all()
            assert error <= expected.grad.float().norm() * 0.01 + 1e-8


def _small_openvla():
    # Prismatic configures process-wide logging when imported.
    with patch("logging.config.dictConfig"):
        pytest.importorskip("prismatic")
    from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
    from transformers import GenerationConfig, LlamaForCausalLM

    from rlinf.models.embodiment.openvla.openvla_action_model import (
        OpenVLAForRLActionPrediction,
    )

    config = OpenVLAConfig(
        text_config={
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "vocab_size": 32064,
        },
        norm_stats={"test": {"action": {"q01": [-1.0] * 7, "q99": [1.0] * 7}}},
    )
    # Keep the real multimodal forward and generation paths, with small modules.
    model = OpenVLAForRLActionPrediction.__new__(OpenVLAForRLActionPrediction)
    torch.nn.Module.__init__(model)
    model.config = config
    model.generation_config = GenerationConfig.from_model_config(config)
    model.language_model = LlamaForCausalLM(config.text_config)

    class VisionBackbone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = torch.nn.Conv2d(3, 16, 1)

        def forward(self, images):
            images = torch.nn.functional.interpolate(images, size=(16, 16))
            return self.projection(images).flatten(2).transpose(1, 2)

    def input_processor(*, text, images, **kwargs):
        batch = len(text)
        return {
            "input_ids": torch.tensor([[1, 0, 3, 29871]]).repeat(batch, 1),
            "attention_mask": torch.tensor([[1, 0, 1, 1]]).repeat(batch, 1),
            "pixel_values": images.float() / 255,
        }

    model.vision_backbone = VisionBackbone()
    model.projector = torch.nn.Linear(16, 16)
    model.value_head = torch.nn.Linear(16, 1)
    model.action_dim = 7
    model.num_action_chunks = 1
    model.unnorm_key = "test"
    model.max_prompt_length = 4
    model._init_logits_processor()
    model.setup_config_and_processor(config, input_processor)
    return model.eval()


def test_openvla_bootstrap_values_match_generation_before_and_after_weight_update():
    torch.manual_seed(1234)
    model = _small_openvla()
    obs = {
        "main_images": torch.randint(0, 256, (2, 2, 2, 3), dtype=torch.uint8),
        "task_descriptions": ["Move the block", "Move the block"],
    }
    for _ in range(2):
        _, result = model.predict_action_batch(
            env_obs=obs, do_sample=True, max_new_tokens=7
        )
        rng_state = torch.random.get_rng_state()
        values = model.predict_value_batch(obs)
        torch.testing.assert_close(values, result["prev_values"])
        assert values.shape == (2, 1)
        assert not values.requires_grad
        assert torch.equal(torch.random.get_rng_state(), rng_state)
        with torch.no_grad():
            model.value_head.weight.add_(0.1)
            model.language_model.model.layers[0].self_attn.q_proj.weight.add_(0.01)


def test_openvla_bootstrap_values_require_a_value_head():
    model = _small_openvla()
    del model.value_head
    with pytest.raises(ValueError, match="requires a value head"):
        model.predict_value_batch({})


class _DummyModel:
    def __init__(self):
        self.device = None

    def to(self, device):
        self.device = device
        return self


@pytest.mark.parametrize("train_expert_only", [False, True])
def test_openpi_dagger_expert_only_freezes_vlm(train_expert_only):
    """Verify expert-only DAgger freezes VLM parameters but trains the expert."""
    from rlinf.models.embodiment.openpi import _freeze_after_load
    from rlinf.models.embodiment.openpi.pi0_config import Pi0Config
    from rlinf.models.embodiment.openpi.tasks.dagger import Pi0DAgger
    from rlinf.utils.utils import collect_param_names_need_sync

    with torch.device("meta"):
        model = Pi0DAgger(Pi0Config(pi05=True), train_expert_only=train_expert_only)
    _freeze_after_load(model, "dagger")
    model.eval()
    model.train()
    assert model.img.training == (not train_expert_only)
    assert model.llm.layers[0].mlps[1].training

    block = model.llm.layers[0]
    vlm_modules = [model.img, model.llm.embedder, block.mlps[0], block.attn.q_proj[0]]
    for module in vlm_modules:
        assert all(
            p.requires_grad == (not train_expert_only) for p in module.parameters()
        )
    for module in [block.mlps[1], block.attn.q_proj[1], model.action_out_proj]:
        assert all(p.requires_grad for p in module.parameters())
    sync_names = collect_param_names_need_sync(model)
    assert "action_out_proj.weight" in sync_names
    assert any(name.startswith("img.") for name in sync_names) != train_expert_only


class _DummyBlock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(4, 4)


class _DummyFSDPModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.block = _DummyBlock()
        self.head = torch.nn.Linear(4, 2)
        self.head._fsdp_wrap_name = "custom_head"


@pytest.fixture
def openwam_eval_cluster(monkeypatch):
    import rlinf.config as config_module
    from rlinf.scheduler.cluster.node import NodeGroupInfo, NodeInfo
    from rlinf.scheduler.hardware import Accelerator, HardwareInfo, HardwareResource

    node = NodeInfo(
        node_labels=[],
        node_rank=0,
        ray_id="test-node",
        node_ip="127.0.0.1",
        num_cpus=32,
        python_interpreter_path=sys.executable,
        default_env_vars={},
        env_vars={},
        hardware_resources=[
            HardwareResource(
                type=Accelerator.HW_TYPE,
                infos=[
                    HardwareInfo(type=Accelerator.HW_TYPE, model="NV_GPU:Mock")
                    for _ in range(4)
                ],
            )
        ],
    )
    group = NodeGroupInfo(label=NodeGroupInfo.DEFAULT_GROUP_LABEL, nodes=[node])
    cluster = SimpleNamespace(
        get_node_group=lambda label=None: group,
        get_node_info=lambda rank: node,
    )
    monkeypatch.setattr(config_module, "Cluster", lambda *args, **kwargs: cluster)
    return cluster


@pytest.fixture
def openwam_eval_recipe(monkeypatch, openwam_eval_cluster):
    import hydra

    repo = Path(__file__).resolve().parents[2]
    # The eval recipes resolve ``env/libero_*`` through ${oc.env:EMBODIED_PATH}.
    monkeypatch.setenv("EMBODIED_PATH", str(repo / "examples/embodiment"))
    monkeypatch.setenv("REPO_PATH", str(repo))

    def load(name, overrides=None, subdir="libero"):
        config_dir = repo / "evaluations" / subdir
        with hydra.initialize_config_dir(
            version_base="1.1", config_dir=str(config_dir)
        ):
            return hydra.compose(config_name=name, overrides=overrides or [])

    return load


@pytest.mark.parametrize(
    ("name", "suite", "max_steps"),
    [
        ("libero_spatial_openwam_eval", "libero_spatial", 600),
        ("libero_object_openwam_eval", "libero_object", 600),
        ("libero_goal_openwam_eval", "libero_goal", 600),
        ("libero_10_openwam_eval", "libero_10", 700),
    ],
)
def test_openwam_libero_eval_recipes_validate(
    openwam_eval_recipe, openwam_eval_cluster, name, suite, max_steps
):
    """Every LIBERO suite recipe follows OpenWAM's LIBERO protocol."""
    from rlinf.config import validate_cfg
    from rlinf.utils.placement import HybridComponentPlacement

    cfg = openwam_eval_recipe(name)
    cfg.runner.task_type = "embodied_eval"
    cfg = validate_cfg(cfg)
    assert cfg.env.eval.task_suite_name == suite
    # benchmarks/libero/policy_config.yml: 600 steps, 700 for libero_10, 30
    # settling steps after every reset.
    assert cfg.env.eval.max_episode_steps == max_steps
    assert cfg.env.eval.max_steps_per_rollout_epoch == max_steps
    assert cfg.env.eval.num_steps_wait == 30
    assert cfg.rollout.model.openwam.inference_horizon == 10
    assert cfg.rollout.model.num_action_chunks == 10
    assert cfg.rollout.model.load_to_device is True
    placement = HybridComponentPlacement(cfg, openwam_eval_cluster)
    env_workers = placement.get_strategy("env").get_placement(openwam_eval_cluster)
    rollout_workers = placement.get_strategy("rollout").get_placement(
        openwam_eval_cluster
    )
    assert [worker.visible_accelerators for worker in env_workers] == [
        ["0"],
        ["1"],
        ["2"],
    ]
    assert [worker.visible_accelerators for worker in rollout_workers] == [["3"]]
    assert cfg.env.eval.total_num_envs == placement.get_world_size("env") == 3
    assert cfg.runner.logger.experiment_name == f"{suite}_openwam_eval"


def test_openwam_libero_eval_smoke_recipe_validates(openwam_eval_recipe):
    """The e2e smoke recipe keeps its short step budget divisible by the chunk."""
    from rlinf.config import validate_cfg

    repo = Path(__file__).resolve().parents[2]
    cfg = openwam_eval_recipe(
        "libero_spatial_openwam_eval",
        subdir=str(repo / "tests/e2e_tests/evaluations"),
    )
    cfg.runner.task_type = "embodied_eval"
    cfg = validate_cfg(cfg)
    env = cfg.env.eval
    assert env.total_num_envs == 1
    assert env.max_episode_steps == env.max_steps_per_rollout_epoch == 30
    assert env.max_steps_per_rollout_epoch % cfg.rollout.model.num_action_chunks == 0
    assert cfg.rollout.model.openwam.inference_horizon == 10
    assert env.skip_intermediate_renders is True


def test_openwam_observation_adapter_smoke():
    observations = {
        "states": np.zeros((2, 7), dtype=np.float32),
        "main_images": np.zeros((2, 16, 16, 3), dtype=np.uint8),
        "task_descriptions": ["pick", "place"],
    }

    assert _infer_batch_size(observations) == 2
    assert _batch_value(observations, ("states",), 1).shape == (7,)
    assert _to_pil(_batch_value(observations, ("main_images",), 0)).size == (16, 16)


def test_openwam_libero_state_adapter_smoke():
    state = np.array([0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 0.04, 0.04], dtype=np.float32)
    eef10 = _libero_state_to_eef10(state)
    assert eef10.shape == (10,)
    np.testing.assert_allclose(eef10[:3], state[:3])
    np.testing.assert_allclose(eef10[3:9], [1, 0, 0, 0, 1, 0])
    assert eef10[9] == -1.0


@pytest.mark.parametrize("shape", [(1, 10), (2, 3, 10)])
def test_openwam_libero_action_adapter(shape):
    angle = 0.4
    action = np.broadcast_to(
        [
            0.25,
            -0.1,
            2,
            np.cos(angle),
            np.sin(angle),
            0,
            -np.sin(angle),
            np.cos(angle),
            0,
            0.75,
        ],
        shape,
    ).copy()
    converted = LiberoEnv.prepare_actions(
        action,
        ActionContext(model_type="openwam", num_action_chunks=3, action_dim=10),
    )
    expected = np.broadcast_to([0.25, -0.1, 1, 0, 0, angle, -0.75], shape[:-1] + (7,))
    np.testing.assert_allclose(converted, expected, atol=1e-7)
    assert converted.dtype == np.float32


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_openwam_libero_action_adapter_rejects_nonfinite_values(value):
    invalid = np.array([[value, 0, 0, 1, 0, 0, 0, 1, 0, 1]], dtype=np.float32)
    with pytest.raises(ValueError, match="non-finite"):
        LiberoEnv.prepare_actions(
            invalid,
            ActionContext(model_type="openwam", num_action_chunks=1, action_dim=10),
        )


@pytest.mark.parametrize("load_fails", [False, True])
def test_openwam_encoder_path_override_stages_checkpoint(tmp_path, load_fails):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "checkpoint_step_1.safetensors").write_bytes(b"weights")
    (checkpoint / "normalization_stats.npy").write_bytes(b"stats")
    (checkpoint / "config.yaml").write_text(
        "model:\n  video_backbone:\n    encoder:\n      name: vjepa2_1\n      model_path: /old/host/path\n",
        encoding="utf-8",
    )
    encoder = tmp_path / "encoder"
    encoder.mkdir()
    original_config = (checkpoint / "config.yaml").read_bytes()

    expected = (
        pytest.raises(RuntimeError, match="checkpoint loader failed")
        if load_fails
        else nullcontext()
    )
    with expected:
        with _checkpoint_with_encoder_override(
            str(checkpoint), str(encoder)
        ) as staged_path:
            staged = Path(staged_path)
            cfg = OmegaConf.load(staged / "config.yaml")
            assert cfg.model.video_backbone.encoder.model_path == str(encoder.resolve())
            assert (staged / "checkpoint_step_1.safetensors").is_symlink()
            assert (staged / "normalization_stats.npy").is_symlink()
            if load_fails:
                raise RuntimeError("checkpoint loader failed")

    assert not Path(staged_path).exists()
    assert (checkpoint / "config.yaml").read_bytes() == original_config


def test_openwam_eval_inference_horizon_truncates_chunks():
    """Eval executes the first ``inference_horizon`` actions of a 32-step chunk."""
    pytest.importorskip("openwam.dataloader.transforms.multiview")

    class _Engine:
        architecture = SimpleNamespace(action_dim=10)

        def generate(self, condition):
            return {"actions": np.tile(np.arange(32, dtype=np.float32)[:, None], 10)}

    obs = {
        "images": np.zeros((2, 8, 8, 3), dtype=np.uint8),
        "task_descriptions": ["a", "b"],
    }
    full = OpenWAMPolicy(_Engine(), num_frames=33, height=8, width=8, denoise_steps=2)
    actions, _ = full.predict_action_batch(obs, mode="eval")
    assert actions.shape == (2, 32, 10)

    policy = OpenWAMPolicy(
        _Engine(),
        num_frames=33,
        height=8,
        width=8,
        denoise_steps=2,
        inference_horizon=10,
    )
    actions, _ = policy.predict_action_batch(obs, mode="eval")
    assert actions.shape == (2, 10, 10)
    assert torch.equal(actions[0, :, 0], torch.arange(10, dtype=torch.float32))

    with pytest.raises(ValueError, match="inference_horizon"):
        OpenWAMPolicy(
            _Engine(),
            num_frames=33,
            height=8,
            width=8,
            denoise_steps=2,
            inference_horizon=33,
        )


def test_openwam_policy_rejects_rl_paths():
    """This adapter trains with SFT and rolls out for evaluation only."""
    engine = SimpleNamespace(architecture=SimpleNamespace(action_dim=10))
    policy = OpenWAMPolicy(engine, num_frames=33, height=8, width=8, denoise_steps=2)
    with pytest.raises(NotImplementedError, match="mode='eval'"):
        policy.predict_action_batch({"task_descriptions": ["a"]}, mode="train")
    with pytest.raises(NotImplementedError, match="SFT and evaluation only"):
        policy(forward_type=ForwardType.SAC)


def test_openwam_sft_forward_delegates_native_loss():
    class _Architecture(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(()))
            self.seen = None

        def prepare_inputs(self, data):
            self.seen = data
            return {"marker": torch.tensor(1.0)}

        def compute_loss(self, **kwargs):
            assert kwargs["lambda_video"] == 0.25
            assert kwargs["lambda_action"] == 0.75
            return {
                "loss": self.weight * 2,
                "loss_video": self.weight.detach(),
                "loss_action": self.weight.detach() * 3,
            }

    architecture = _Architecture()
    engine = type("_Engine", (), {"architecture": architecture})()
    policy = OpenWAMPolicy(
        engine,
        num_frames=33,
        height=384,
        width=320,
        denoise_steps=10,
        lambda_video=0.25,
        lambda_action=0.75,
    )
    sample = {"video": [], "prompt": "pick"}
    output = policy(forward_type=ForwardType.SFT, data=[sample])
    assert output["loss"].requires_grad
    assert architecture.seen == [sample]
    assert output["loss_action"].item() == 3
    assert set(policy.state_dict()) == {"architecture.weight"}


def test_custom_model_registration_smoke():
    model_type = f"custom_model_smoke_{int(time.time() * 1000)}"
    received = {"torch_dtype": None}

    def _builder(cfg, torch_dtype):
        received["torch_dtype"] = torch_dtype
        return _DummyModel()

    register_model(model_type, _builder, category="embodied")

    supported_model = SupportedModel(model_type)
    assert supported_model.value == model_type

    cfg = OmegaConf.create(
        {
            "model_type": model_type,
            "precision": "fp32",
            "is_lora": False,
        }
    )
    model = get_model(cfg)

    assert isinstance(model, _DummyModel)
    assert received["torch_dtype"] == torch.float32


class _TinyProjModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(5, 4)
        self.proj = torch.nn.Linear(4, 3)


def test_get_model_folds_scaled_lora_adapters_into_the_base_weights(tmp_path):
    peft = pytest.importorskip("peft")
    torch.manual_seed(0)
    base = _TinyProjModel()
    adapted = peft.get_peft_model(
        _clone_module(base),
        peft.LoraConfig(
            r=2,
            lora_alpha=4,
            target_modules=["embed", "proj"],
            init_lora_weights=False,
        ),
    )
    adapted.save_pretrained(tmp_path)
    proj = adapted.base_model.model.proj
    update = (proj.lora_B["default"].weight @ proj.lora_A["default"].weight) * (4 / 2)
    embed = adapted.base_model.model.embed
    embed_update = (
        embed.lora_embedding_B["default"] @ embed.lora_embedding_A["default"]
    ).T * (4 / 2)
    model_type = f"custom_model_merged_lora_{int(time.time() * 1000)}"
    register_model(model_type, lambda cfg, torch_dtype: _clone_module(base))

    model = get_model(
        OmegaConf.create(
            {
                "model_type": model_type,
                "precision": "fp32",
                "is_lora": False,
                "load_to_device": False,
                "merged_loras": [{"path": str(tmp_path), "scale": 0.5}],
            }
        )
    )

    assert torch.allclose(model.proj.weight, base.proj.weight + 0.5 * update, atol=1e-6)
    assert torch.allclose(
        model.embed.weight, base.embed.weight + 0.5 * embed_update, atol=1e-6
    )
    assert not any("lora" in name for name, _ in model.named_parameters())
    # Without a trainable LoRA on top, the merged weights are fully fine-tuned.
    assert all(param.requires_grad for param in model.parameters())


def _clone_module(module: torch.nn.Module) -> torch.nn.Module:
    clone = type(module)()
    clone.load_state_dict(module.state_dict())
    return clone


def test_custom_model_registration_with_fsdp_wrap_policy():
    model_type = f"custom_model_fsdp_{int(time.time() * 1000)}"

    def _builder(cfg, torch_dtype):
        return _DummyFSDPModel()

    register_model(
        model_type,
        _builder,
        category="embodied",
    )

    cfg = OmegaConf.create(
        {
            "model_type": model_type,
            "precision": "fp32",
            "is_lora": False,
        }
    )
    fsdp_cfg = OmegaConf.create(
        {
            "wrap_policy": {
                "transformer_layer_cls_to_wrap": ["_DummyBlock"],
                "module_classes_to_wrap": ["_DummyBlock"],
                "no_split_names": ["custom_head"],
            },
            "use_orig_params": True,
        }
    )
    model = get_model(cfg)
    model.extra = torch.nn.Sequential(torch.nn.Linear(2, 2))
    model.extra._fsdp_wrap_role = "independent_component"
    wrap_policy = get_fsdp_wrap_policy(
        module=model,
        config=fsdp_cfg,
        is_lora=False,
        model_type=model_type,
    )

    assert wrap_policy is not None
    assert wrap_policy(module=model.block, recurse=False, nonwrapped_numel=0)
    assert wrap_policy(module=model.head, recurse=False, nonwrapped_numel=0)
    assert wrap_policy(module=model.extra, recurse=False, nonwrapped_numel=0)


@pytest.mark.parametrize(
    "memory_enabled,history_config,use_rlt,error",
    [
        (False, None, False, None),
        (False, None, True, None),
        (False, {"num_frames": 8, "stride": 70}, False, None),
        (True, {"num_frames": 8, "stride": 70}, False, None),
        (True, None, False, "requires data.short_memory"),
        (False, {"num_frames": 8, "stride": 70}, True, "requires the RLT loader"),
        (True, {"num_frames": 8, "stride": 70}, True, "requires the RLT loader"),
    ],
)
def test_openpi_sft_validates_history_config(
    memory_enabled, history_config, use_rlt, error
):
    from rlinf.config import validate_sft_cfg

    cfg = OmegaConf.create(
        {
            "runner": {},
            "data": {"train_data_paths": "dataset", "short_memory": history_config},
            "actor": {
                "global_batch_size": 8,
                "micro_batch_size": 2,
                "model": {
                    "model_type": "openpi",
                    "openpi": {"short_memory": memory_enabled, "use_rlt": use_rlt},
                },
            },
        }
    )
    if error is None:
        validate_sft_cfg(cfg)
        assert cfg.actor.model.openpi.short_memory is memory_enabled
        assert cfg.data.short_memory == history_config
    else:
        with pytest.raises(AssertionError, match=error):
            validate_sft_cfg(cfg)


def test_openpi_eval_requires_history():
    cfg = OmegaConf.create(
        {
            "runner": {"task_type": "embodied_eval"},
            "env": {"eval": {"short_memory": None}},
            "rollout": {
                "model": {
                    "model_type": "openpi",
                    "num_action_chunks": 5,
                    "num_steps": 5,
                    "openpi": {
                        "config_name": "pi05_libero",
                        "task": "eval",
                        "short_memory": True,
                    },
                }
            },
        }
    )
    with pytest.raises(AssertionError, match="requires env.eval.short_memory"):
        validate_embodied_cfg(cfg)


@pytest.fixture
def siglip_with_history():
    torch.manual_seed(0)
    vision = SigLIPViT(variant="mu/32", pool_type="none")
    vision.encoder = Encoder(
        vision.width,
        3,
        vision.num_heads,
        vision.mlp_dim,
        temporal_layers=(0, 1),
        drop_history_layer=1,
    )
    return vision


@pytest.mark.parametrize("num_frames", [1, 3, 8])
@pytest.mark.parametrize("precomputed", [False, True])
def test_siglip_current_only_matches_single_frame(
    siglip_with_history, num_frames, precomputed
):
    vision = siglip_with_history.eval()
    images = torch.randn(2, num_frames, 224, 224, 3)
    frame_mask = torch.zeros(2, num_frames, dtype=torch.bool)
    frame_mask[:, -1] = True
    time_offsets = torch.arange(1 - num_frames, 1).float().expand(2, -1)

    with torch.no_grad():
        expected = vision(images[:, -1])[0]
        actual, _ = vision(
            images,
            frame_mask=frame_mask,
            time_offsets=time_offsets,
            current_only=True if precomputed else None,
        )

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_siglip_attention_preserves_outputs_and_gradients():
    torch.manual_seed(0)
    block = Encoder1DBlock(dim=32, num_heads=2).double().train()
    reference = copy.deepcopy(block)

    def request_weights(module, args, kwargs):
        return args, {**kwargs, "need_weights": True}

    reference.attn.register_forward_pre_hook(request_weights, with_kwargs=True)
    returned_weights = []
    block.attn.register_forward_hook(
        lambda module, args, output: returned_weights.append(output[1])
    )
    inputs = torch.randn(2, 5, 32, dtype=torch.float64, requires_grad=True)
    reference_inputs = inputs.detach().clone().requires_grad_()

    actual = block(inputs)
    expected = reference(reference_inputs)
    assert returned_weights == [None]
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
    actual.square().sum().backward()
    expected.square().sum().backward()
    torch.testing.assert_close(
        inputs.grad, reference_inputs.grad, rtol=1e-10, atol=1e-10
    )
    for parameter, reference_parameter in zip(
        block.parameters(), reference.parameters()
    ):
        torch.testing.assert_close(
            parameter.grad, reference_parameter.grad, rtol=1e-10, atol=1e-10
        )


def _batch_invariant_cuda_skip_reason() -> str | None:
    if torch.version.cuda is None or not torch.cuda.is_available():
        return "Requires NVIDIA CUDA"
    if torch.cuda.get_device_capability()[0] < 8:
        return "Requires NVIDIA Ampere (SM80+) GPU"
    if not (
        hasattr(torch.library, "triton_op") and hasattr(torch.library, "wrap_triton")
    ):
        return "Requires PyTorch 2.6+ torch.library Triton ops"
    return None


_BATCH_INVARIANT_CUDA_SKIP_REASON = _batch_invariant_cuda_skip_reason()
_requires_batch_invariant_cuda = pytest.mark.skipif(
    _BATCH_INVARIANT_CUDA_SKIP_REASON is not None,
    reason=_BATCH_INVARIANT_CUDA_SKIP_REASON or "",
)


@_requires_batch_invariant_cuda
@pytest.mark.parametrize("out_features", [37, 192])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("bias", [True, False])
def test_batch_invariant_linear(out_features, dtype, bias):
    pytest.importorskip("triton")
    from rlinf.models.embodiment.openpi.modules.batch_invariant import (
        BatchInvariantLinear,
    )

    previous_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        linear = BatchInvariantLinear(
            67, out_features, bias=bias, device="cuda", dtype=dtype
        )
        if not bias:
            assert linear.bias is None
        reference = torch.nn.Linear(
            67, out_features, bias=bias, device="cuda", dtype=dtype
        )
        reference.load_state_dict(linear.state_dict())
        samples = torch.randn(3, 5, 67, device="cuda", dtype=dtype, requires_grad=True)
        # Take the same sample from a different tile and row offset in a larger batch.
        neighbors = torch.randn(7, 5, 67, device="cuda", dtype=dtype)
        larger = torch.cat((neighbors, samples.detach(), neighbors))

        actual = linear(samples)
        torch.testing.assert_close(
            actual.detach(), linear(larger)[7:10], rtol=0, atol=0
        )
        # Verify exact invariance across batch sizes spanning 1..128 rows.
        batch_128 = torch.randn(128, 67, device="cuda", dtype=dtype)
        with torch.no_grad():
            full_128 = linear(batch_128)
            for micro in (1, 7, 33, 64):
                split_128 = torch.cat([linear(p) for p in batch_128.split(micro)])
                torch.testing.assert_close(split_128, full_128, rtol=0, atol=0)
        if dtype == torch.bfloat16 and out_features == 192:
            # Cover the k < 64, n >= 128 tile branch and k == 0 edge case.
            narrow = BatchInvariantLinear(
                32, 192, bias=bias, device="cuda", dtype=dtype
            )
            narrow_x = torch.randn(16, 32, device="cuda", dtype=dtype)
            torch.testing.assert_close(
                narrow(narrow_x),
                torch.nn.functional.linear(narrow_x, narrow.weight, narrow.bias),
            )
            empty_k = BatchInvariantLinear(0, 16, bias=bias, device="cuda", dtype=dtype)
            empty_x = torch.empty(4, 0, device="cuda", dtype=dtype, requires_grad=True)
            empty_out = empty_k(empty_x)
            expected_empty = (
                empty_k.bias.detach().expand(4, 16)
                if bias
                else torch.zeros(4, 16, device="cuda", dtype=dtype)
            )
            torch.testing.assert_close(empty_out.detach(), expected_empty)
            empty_out.sum().backward()
            assert empty_x.grad is not None and empty_x.grad.shape == (4, 0)
        ref_samples = samples.detach().clone().requires_grad_()
        expected = reference(ref_samples)
        tol = {"rtol": 1e-2, "atol": 1e-2} if dtype == torch.float16 else {}
        torch.testing.assert_close(actual, expected, **tol)
        grad = torch.randn_like(actual)
        actual.backward(grad)
        expected.backward(grad)
        torch.testing.assert_close(samples.grad, ref_samples.grad, **tol)
        torch.testing.assert_close(linear.weight.grad, reference.weight.grad, **tol)
        if bias:
            torch.testing.assert_close(linear.bias.grad, reference.bias.grad, **tol)
    finally:
        torch.set_float32_matmul_precision(previous_precision)


@_requires_batch_invariant_cuda
def test_batch_invariant_linear_conditional_saved_tensors():
    pytest.importorskip("triton")
    from rlinf.models.embodiment.openpi.modules.batch_invariant import (
        BatchInvariantLinear,
    )

    torch.manual_seed(0)
    layer = BatchInvariantLinear(67, 37, bias=True, device="cuda", dtype=torch.bfloat16)
    grad = torch.randn(3, 5, 37, device="cuda", dtype=torch.bfloat16)

    # 1. Frozen weights (e.g. LoRA base layers) must not retain activation inputs.
    layer.weight.requires_grad_(False)
    layer.bias.requires_grad_(False)
    x = torch.randn(3, 5, 67, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_()
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(
        lambda t: (saved.append(t), t)[1], lambda t: t
    ):
        out = layer(x)
    assert len(saved) == 1 and saved[0].data_ptr() == layer.weight.data_ptr()
    out.backward(grad)
    torch.nn.functional.linear(x_ref, layer.weight, layer.bias).backward(grad)
    torch.testing.assert_close(x.grad, x_ref.grad)

    # 2. Frozen inputs must not retain weights.
    layer.weight.requires_grad_(True)
    layer.bias.requires_grad_(True)
    layer.zero_grad(set_to_none=True)
    x_frozen = x.detach()
    w_ref = layer.weight.detach().clone().requires_grad_()
    b_ref = layer.bias.detach().clone().requires_grad_()
    saved.clear()
    with torch.autograd.graph.saved_tensors_hooks(
        lambda t: (saved.append(t), t)[1], lambda t: t
    ):
        out = layer(x_frozen)
    assert len(saved) == 1 and saved[0].data_ptr() == x_frozen.data_ptr()
    out.backward(grad)
    torch.nn.functional.linear(x_frozen, w_ref, b_ref).backward(grad)
    torch.testing.assert_close(layer.weight.grad, w_ref.grad)
    torch.testing.assert_close(layer.bias.grad, b_ref.grad)

    # 3. Bias-only grad saves neither inputs nor weights.
    layer.weight.requires_grad_(False)
    layer.zero_grad(set_to_none=True)
    saved.clear()
    with torch.autograd.graph.saved_tensors_hooks(
        lambda t: (saved.append(t), t)[1], lambda t: t
    ):
        out = layer(x_frozen)
    assert saved == []
    out.backward(grad)
    torch.testing.assert_close(layer.bias.grad, grad.reshape(-1, 37).sum(dim=0))


def test_batch_invariant_ops_cpu_guards_and_config(monkeypatch):
    from hydra import compose, initialize_config_dir

    from rlinf.models.embodiment.openpi import get_model
    from rlinf.models.embodiment.openpi.modules import batch_invariant
    from rlinf.models.embodiment.openpi.modules import siglip as siglip_mod
    from rlinf.models.embodiment.openpi.modules.batch_invariant import (
        BatchInvariantLinear,
        batch_invariant_linear,
        batch_invariant_patch_embedding,
        batch_invariant_rms_var,
        replace_linear_modules,
    )
    from rlinf.models.embodiment.openpi.modules.lora import (
        FeedForward as LoRAFeedForward,
    )
    from rlinf.models.embodiment.openpi.modules.lora import LoRAConfig
    from rlinf.models.embodiment.openpi.modules.siglip import Float32Conv2d
    from rlinf.models.embodiment.openpi.pi0 import Pi0
    from rlinf.models.embodiment.openpi.pi0_config import Pi0Config

    cpu_x, cpu_w = torch.randn(2, 4), torch.randn(3, 4)
    for fn, args, pattern in (
        (batch_invariant_linear, (torch.tensor(1.0), cpu_w), "at least 1 dimension"),
        (batch_invariant_linear, (cpu_x, torch.randn(3, 4, 1)), "2D weight"),
        (batch_invariant_linear, (cpu_x, cpu_w), "same NVIDIA CUDA device"),
        (batch_invariant_rms_var, (torch.tensor(1.0),), "at least 1 dimension"),
        (batch_invariant_rms_var, (cpu_x,), "NVIDIA CUDA"),
        (
            batch_invariant_patch_embedding,
            (torch.randn(3, 8, 8), torch.randn(4, 3, 4, 4), None),
            "4D NCHW image",
        ),
        (
            batch_invariant_patch_embedding,
            (torch.randn(1, 3, 8, 8), torch.randn(4, 12), None),
            "4D weight",
        ),
        (
            batch_invariant_patch_embedding,
            (torch.randn(1, 4, 8, 8), torch.randn(4, 3, 4, 4), None),
            "input channels",
        ),
        (
            batch_invariant_patch_embedding,
            (torch.randn(1, 3, 2, 8), torch.randn(4, 3, 4, 4), None),
            "smaller than patch size",
        ),
    ):
        with pytest.raises(ValueError, match=pattern):
            fn(*args)

    for conv_kwargs in (
        {"stride": 2},
        {"stride": 4, "padding": 1},
        {"stride": 4, "dilation": 2},
        {"stride": 4, "groups": 2},
    ):
        with pytest.raises(ValueError, match="patch_embed_fn"):
            Float32Conv2d(
                4,
                8,
                kernel_size=4,
                patch_embed_fn=batch_invariant_patch_embedding,
                **conv_kwargs,
            )

    class CustomLinear(torch.nn.Linear):
        pass

    with torch.device("meta"):
        container = torch.nn.Module()
        container.seq = torch.nn.Sequential(
            torch.nn.Linear(8, 16),
            torch.nn.ReLU(),
            torch.nn.Linear(16, 4, bias=False),
        )
        container.mods = torch.nn.ModuleList(
            [torch.nn.Linear(4, 4), CustomLinear(4, 4)]
        )
        container.eval()
        orig_keys = list(container.state_dict().keys())
        orig_w0, orig_b0, orig_custom = (
            container.seq[0].weight,
            container.seq[0].bias,
            container.mods[1],
        )
        assert replace_linear_modules(container) is container
        assert list(container.state_dict().keys()) == orig_keys
        assert type(container.seq[0]) is BatchInvariantLinear
        assert container.seq[0].weight is orig_w0 and container.seq[0].bias is orig_b0
        assert container.seq[0].training is False
        assert (
            type(container.seq[2]) is BatchInvariantLinear
            and container.seq[2].bias is None
            and "bias" in container.seq[2]._parameters
        )
        assert type(container.mods[0]) is BatchInvariantLinear
        assert (
            container.mods[1] is orig_custom and type(container.mods[1]) is CustomLinear
        )
        assert (
            type(replace_linear_modules(torch.nn.Linear(4, 2))) is BatchInvariantLinear
        )

        pi0 = Pi0(
            Pi0Config(
                paligemma_variant="dummy",
                action_expert_variant="dummy",
                batch_invariant_ops=False,
            )
        )
        pi0.llm.layers[0].mlps[1] = LoRAFeedForward(64, 128, LoRAConfig(rank=4))
    with pytest.raises(ValueError, match="standard Gemma FeedForward"):
        pi0._enable_batch_invariant_ops()
    with pytest.raises(ValueError, match="pytorch_numerics"):
        Pi0Config(batch_invariant_ops=True, pytorch_numerics=True)

    # Wrapped attn.out_proj (e.g. PEFT LoRA) must be called rather than bypassed.
    block = siglip_mod.Encoder1DBlock(dim=16, num_heads=2, mlp_dim=32)
    block.linear_fn = torch.nn.functional.linear
    called = []

    class _WrappedOutProj(torch.nn.Module):
        def __init__(self, base):
            super().__init__()
            self.weight, self.bias = base.weight, base.bias

        def forward(self, inp):
            called.append(inp.shape)
            return torch.nn.functional.linear(inp, self.weight, self.bias) + 1.0

    block.attn.out_proj = _WrappedOutProj(block.attn.out_proj)
    monkeypatch.setattr(siglip_mod, "sdpa_kernel", lambda *a, **kw: nullcontext())
    with torch.no_grad():
        block(torch.randn(2, 4, 16))
    assert called == [torch.Size([2, 4, 16])]

    for invalid_value in ("true", 1, None):
        with pytest.raises(ValueError, match="openpi.batch_invariant_ops"):
            get_model(
                OmegaConf.create({"openpi": {"batch_invariant_ops": invalid_value}})
            )

    cfg = OmegaConf.create(
        {
            "model_path": "/nonexistent/checkpoint",
            "openpi": {"batch_invariant_ops": True},
        }
    )
    try:
        batch_invariant._is_sm80_or_newer.cache_clear()
        monkeypatch.setattr(batch_invariant, "triton", None)
        with pytest.raises(ImportError, match="Triton"):
            get_model(cfg)

        monkeypatch.setattr(batch_invariant, "triton", object())
        monkeypatch.setattr(torch.version, "cuda", None)
        with pytest.raises(ValueError, match="SM80"):
            get_model(cfg)

        monkeypatch.setattr(torch.version, "cuda", "12.4")
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        with pytest.raises(ValueError, match="SM80"):
            get_model(cfg)

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(
            torch.cuda, "get_device_capability", lambda device=None: (7, 5)
        )
        with pytest.raises(ValueError, match="SM80"):
            get_model(cfg)
    finally:
        batch_invariant._is_sm80_or_newer.cache_clear()

    repo_root = Path(__file__).resolve().parents[2]
    for rel_path in (
        "examples/embodiment/config/model/pi0.yaml",
        "examples/embodiment/config/model/pi0_5.yaml",
        "examples/sft/config/model/pi0.yaml",
        "examples/sft/config/model/pi0_5.yaml",
    ):
        assert OmegaConf.load(repo_root / rel_path).openpi.batch_invariant_ops is False
    monkeypatch.setenv("EMBODIED_PATH", str(repo_root / "examples/embodiment"))
    with initialize_config_dir(
        version_base="1.1", config_dir=str(repo_root / "examples/embodiment/config")
    ):
        override_cfg = compose(
            config_name="libero_spatial_ppo_openpi",
            overrides=["actor.model.openpi.batch_invariant_ops=true"],
        )
    assert override_cfg.actor.model.openpi.batch_invariant_ops is True


@_requires_batch_invariant_cuda
@pytest.mark.parametrize("layout", ["transposed", "strided"])
def test_batch_invariant_linear_strided_and_transposed_weights(layout):
    pytest.importorskip("triton")
    from rlinf.models.embodiment.openpi.modules.batch_invariant import (
        batch_invariant_linear,
    )

    previous_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        torch.manual_seed(0)
        x = torch.randn(3, 5, 67, device="cuda", requires_grad=True)
        x_ref = x.detach().clone().requires_grad_()
        if layout == "transposed":
            w_base = torch.randn(67, 37, device="cuda", requires_grad=True)
            w_ref_base = w_base.detach().clone().requires_grad_()
            w, w_ref = w_base.T, w_ref_base.T
        else:
            w_base = torch.randn(37, 134, device="cuda", requires_grad=True)
            w_ref_base = w_base.detach().clone().requires_grad_()
            w, w_ref = w_base[:, ::2], w_ref_base[:, ::2]
        assert not w.is_contiguous()
        b = torch.randn(37, device="cuda", requires_grad=True)
        b_ref = b.detach().clone().requires_grad_()

        actual = batch_invariant_linear(x, w, b)
        expected = torch.nn.functional.linear(x_ref, w_ref, b_ref)
        torch.testing.assert_close(actual, expected)
        larger = torch.cat((torch.randn(7, 5, 67, device="cuda"), x.detach()))
        torch.testing.assert_close(
            actual.detach(),
            batch_invariant_linear(larger, w, b)[7:],
            rtol=0,
            atol=0,
        )

        grad = torch.randn_like(actual)
        actual.backward(grad)
        expected.backward(grad)
        torch.testing.assert_close(x.grad, x_ref.grad)
        torch.testing.assert_close(w_base.grad, w_ref_base.grad)
        torch.testing.assert_close(b.grad, b_ref.grad)
    finally:
        torch.set_float32_matmul_precision(previous_precision)


@_requires_batch_invariant_cuda
def test_batch_invariant_linear_cuda_autocast_and_dtype_guards():
    pytest.importorskip("triton")
    from rlinf.models.embodiment.openpi.modules.batch_invariant import (
        BatchInvariantLinear,
        batch_invariant_linear,
    )

    torch.manual_seed(0)
    linear = BatchInvariantLinear(67, 37, bias=True, device="cuda", dtype=torch.float32)
    reference = torch.nn.Linear(67, 37, bias=True, device="cuda", dtype=torch.float32)
    reference.load_state_dict(linear.state_dict())
    samples = torch.randn(3, 5, 67, device="cuda", requires_grad=True)
    ref_samples = samples.detach().clone().requires_grad_()
    larger = torch.cat((torch.randn(7, 5, 67, device="cuda"), samples.detach()))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        actual_amp = linear(samples)
        actual_amp_large = linear(larger)[7:]
        expected_amp = reference(ref_samples)
    assert actual_amp.dtype is torch.bfloat16
    torch.testing.assert_close(
        actual_amp.detach(), actual_amp_large.detach(), rtol=0, atol=0
    )
    torch.testing.assert_close(actual_amp, expected_amp)
    grad_amp = torch.randn_like(actual_amp)
    actual_amp.backward(grad_amp)
    expected_amp.backward(grad_amp)
    assert samples.grad.dtype is torch.float32
    assert linear.weight.grad.dtype is torch.float32
    assert linear.bias.grad.dtype is torch.float32
    torch.testing.assert_close(samples.grad, ref_samples.grad)
    torch.testing.assert_close(linear.weight.grad, reference.weight.grad)
    torch.testing.assert_close(linear.bias.grad, reference.bias.grad)

    # Matching PyTorch autocast: only fp32 tensors downcast; bf16 weights are never
    # silently cast to fp16, and mixed fp16/bf16 still raises a dtype error.
    bf16_layer = BatchInvariantLinear(
        67, 37, bias=True, device="cuda", dtype=torch.bfloat16
    )
    bf16_x = torch.randn(2, 67, device="cuda", dtype=torch.bfloat16)
    with torch.autocast("cuda", dtype=torch.float16):
        assert bf16_layer(bf16_x).dtype is torch.bfloat16
        with pytest.raises(ValueError, match="matching input, weight, and bias dtypes"):
            bf16_layer(samples.detach())

    with pytest.raises(ValueError, match="matching input, weight, and bias dtypes"):
        batch_invariant_linear(samples.detach(), bf16_layer.weight)
    with pytest.raises(ValueError, match="FP32, BF16, or FP16"):
        batch_invariant_linear(
            samples.detach(), torch.randn(37, 67, device="cuda", dtype=torch.float64)
        )


@_requires_batch_invariant_cuda
def test_batch_invariant_linear_torch_compile():
    pytest.importorskip("triton")
    from rlinf.models.embodiment.openpi.modules.batch_invariant import (
        BatchInvariantLinear,
        batch_invariant_linear,
    )
    from rlinf.models.embodiment.openpi.modules.gemma import FeedForward

    previous_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        torch.manual_seed(0)
        compiled_layer = torch.compile(
            BatchInvariantLinear(67, 37, bias=True, device="cuda", dtype=torch.float32),
            fullgraph=True,
            dynamic=True,
        )
        w_t = torch.randn(67, 37, device="cuda", requires_grad=True)
        b_t = torch.randn(37, device="cuda", requires_grad=True)

        @torch.compile(fullgraph=True, dynamic=True)
        def compiled_transposed(inp, weight_t, bias_t):
            return batch_invariant_linear(inp, weight_t.T, bias_t)

        ffn = FeedForward(64, 128, linear_fn=batch_invariant_linear).to(
            device="cuda", dtype=torch.bfloat16
        )
        compiled_ffn = torch.compile(ffn, fullgraph=True, dynamic=True)

        for batch in (2, 5):
            inp = torch.randn(batch, 4, 67, device="cuda", requires_grad=True)
            out = compiled_layer(inp)
            out_ref = torch.nn.functional.linear(
                inp.detach(),
                compiled_layer.weight.detach(),
                compiled_layer.bias.detach(),
            )
            torch.testing.assert_close(out.detach(), out_ref)
            out.sum().backward()
            assert inp.grad is not None and torch.isfinite(inp.grad).all()

            inp2 = torch.randn(batch, 67, device="cuda", requires_grad=True)
            out2 = compiled_transposed(inp2, w_t, b_t)
            out2_ref = torch.nn.functional.linear(
                inp2.detach(), w_t.T.detach(), b_t.detach()
            )
            torch.testing.assert_close(out2.detach(), out2_ref)
            out2.sum().backward()
            assert inp2.grad is not None and torch.isfinite(inp2.grad).all()

            ffn_inp = torch.randn(
                batch, 8, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True
            )
            ffn_out = compiled_ffn(ffn_inp)
            with torch.no_grad():
                ffn_eager = ffn(ffn_inp.detach())
            torch.testing.assert_close(ffn_out.detach(), ffn_eager, rtol=0, atol=0)
            ffn_out.sum().backward()
            assert ffn_inp.grad is not None and torch.isfinite(ffn_inp.grad).all()
    finally:
        torch.set_float32_matmul_precision(previous_precision)


@_requires_batch_invariant_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_batch_invariant_rms_var(dtype):
    pytest.importorskip("triton")
    from rlinf.models.embodiment.openpi.modules.batch_invariant import (
        batch_invariant_rms_var,
    )

    torch.manual_seed(0)
    x = torch.randn(16, 10, 1024, device="cuda", dtype=dtype, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_()
    actual = batch_invariant_rms_var(x)
    expected = torch.mean(x_ref.float() ** 2, dim=-1, keepdim=True)
    torch.testing.assert_close(actual, expected)
    with torch.no_grad():
        for micro in (1, 2, 4, 8):
            split = torch.cat(
                [batch_invariant_rms_var(part) for part in x.detach().split(micro)]
            )
            torch.testing.assert_close(split, actual.detach(), rtol=0, atol=0)
    grad = torch.randn_like(actual) * 1e-3
    actual.backward(grad)
    expected.backward(grad)
    torch.testing.assert_close(x.grad, x_ref.grad)

    empty_d = torch.empty(4, 0, device="cuda", dtype=dtype, requires_grad=True)
    empty_out = batch_invariant_rms_var(empty_d)
    assert empty_out.shape == (4, 1) and torch.all(empty_out == 0)
    empty_out.sum().backward()
    assert empty_d.grad is not None and empty_d.grad.shape == (4, 0)


@_requires_batch_invariant_cuda
def test_batch_invariant_patch_embedding():
    pytest.importorskip("triton")
    from rlinf.models.embodiment.openpi.modules.batch_invariant import (
        batch_invariant_patch_embedding,
    )

    previous_precision = torch.get_float32_matmul_precision()
    previous_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    try:
        image = torch.randn(2, 3, 14, 21, device="cuda", requires_grad=True)
        weight = torch.randn(32, 3, 7, 7, device="cuda", requires_grad=True)
        bias = torch.randn(32, device="cuda", requires_grad=True)

        actual = batch_invariant_patch_embedding(image, weight, bias)
        expected = torch.nn.functional.conv2d(image, weight, bias, stride=7)
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=5e-5)
        larger = torch.cat((image.detach().repeat(3, 1, 1, 1), image))
        torch.testing.assert_close(
            actual.detach(),
            batch_invariant_patch_embedding(larger, weight, bias)[-2:],
            rtol=0,
            atol=0,
        )
        grad = torch.randn_like(actual)
        args = (image, weight, bias)
        for actual_grad, expected_grad in zip(
            torch.autograd.grad(actual, args, grad),
            torch.autograd.grad(expected, args, grad),
        ):
            torch.testing.assert_close(actual_grad, expected_grad, atol=2e-5, rtol=5e-5)
    finally:
        torch.set_float32_matmul_precision(previous_precision)
        torch.backends.cudnn.allow_tf32 = previous_cudnn_tf32


@pytest.mark.parametrize("pi05", [False, True])
def test_openpi_batch_invariant_wiring_and_state_dict(pi05):
    from rlinf.models.embodiment.openpi.modules.batch_invariant import (
        BatchInvariantLinear,
        batch_invariant_linear,
        batch_invariant_patch_embedding,
        batch_invariant_rms_var,
    )
    from rlinf.models.embodiment.openpi.pi0 import Pi0
    from rlinf.models.embodiment.openpi.pi0_config import Pi0Config
    from rlinf.models.embodiment.openpi.tasks.rl import Pi0RL, Pi0RLConfig

    with torch.device("meta"):
        baseline = Pi0(
            Pi0Config(
                paligemma_variant="dummy",
                action_expert_variant="dummy",
                pi05=pi05,
                batch_invariant_ops=False,
            )
        )
        invariant = Pi0(
            Pi0Config(
                paligemma_variant="dummy",
                action_expert_variant="dummy",
                pi05=pi05,
                batch_invariant_ops=True,
            )
        )

    assert list(invariant.state_dict().keys()) == list(baseline.state_dict().keys())
    assert all(
        layer.linear_fn is None and layer.attn.batch_first is True
        for layer in baseline.img.encoder.layers
    )
    assert all(
        layer.linear_fn is batch_invariant_linear
        and type(layer.mlp.fc1) is BatchInvariantLinear
        and type(layer.mlp.fc2) is BatchInvariantLinear
        for layer in invariant.img.encoder.layers
    )
    assert type(invariant.img.head) is BatchInvariantLinear
    assert invariant.img.stem.patch_embed_fn is batch_invariant_patch_embedding
    assert baseline.img.stem.patch_embed_fn is None
    assert type(invariant.action_in_proj) is BatchInvariantLinear
    assert type(invariant.action_out_proj) is BatchInvariantLinear
    assert invariant.action_in_proj._fsdp_wrap_name == "action_in_proj"
    assert invariant.action_out_proj._fsdp_wrap_name == "action_out_proj"
    if pi05:
        assert type(invariant.time_mlp_in) is BatchInvariantLinear
        assert type(invariant.time_mlp_out) is BatchInvariantLinear
        assert invariant.time_mlp_in._fsdp_wrap_name == "time_mlp_in"
        assert invariant.time_mlp_out._fsdp_wrap_name == "time_mlp_out"
        assert type(invariant.llm.final_norms[1].ada_modulation) is BatchInvariantLinear
    else:
        assert type(invariant.state_proj) is BatchInvariantLinear
        assert type(invariant.action_time_mlp_in) is BatchInvariantLinear
        assert type(invariant.action_time_mlp_out) is BatchInvariantLinear
        assert invariant.state_proj._fsdp_wrap_name == "state_proj"
        assert invariant.action_time_mlp_in._fsdp_wrap_name == "action_time_mlp_in"
        assert invariant.action_time_mlp_out._fsdp_wrap_name == "action_time_mlp_out"
    assert all(
        norm.rms_var_fn is batch_invariant_rms_var for norm in invariant.llm.final_norms
    )
    for layer in invariant.llm.layers:
        assert layer.attn.batch_invariant_attention is True
        for proj in (
            layer.attn.q_proj,
            layer.attn.k_proj,
            layer.attn.v_proj,
            layer.attn.o_proj,
        ):
            assert type(proj[0]) is BatchInvariantLinear
            assert type(proj[1]) is BatchInvariantLinear
        assert layer.mlps[0].linear_fn is batch_invariant_linear
        assert layer.mlps[1].linear_fn is batch_invariant_linear
        assert all(
            norm.rms_var_fn is batch_invariant_rms_var
            for norm in (*layer.pre_attention_norms, *layer.pre_ffw_norms)
        )
        if pi05:
            assert (
                type(layer.pre_attention_norms[1].ada_modulation)
                is BatchInvariantLinear
            )
            assert type(layer.pre_ffw_norms[1].ada_modulation) is BatchInvariantLinear

    rl_cfg = Pi0RLConfig(add_value_head=True, noise_method="flow_noise")
    with torch.device("meta"):
        baseline_rl = Pi0RL(
            Pi0Config(
                paligemma_variant="dummy",
                action_expert_variant="dummy",
                pi05=pi05,
                batch_invariant_ops=False,
            ),
            rl_cfg=rl_cfg,
        )
        invariant_rl = Pi0RL(
            Pi0Config(
                paligemma_variant="dummy",
                action_expert_variant="dummy",
                pi05=pi05,
                batch_invariant_ops=True,
            ),
            rl_cfg=rl_cfg,
        )
    assert list(invariant_rl.state_dict().keys()) == list(
        baseline_rl.state_dict().keys()
    )
    vh_linears = [
        m for m in invariant_rl.value_head.modules() if isinstance(m, torch.nn.Linear)
    ]
    noise_linears = [
        m for m in invariant_rl.noise_head.modules() if isinstance(m, torch.nn.Linear)
    ]
    assert vh_linears and all(type(m) is BatchInvariantLinear for m in vh_linears)
    assert noise_linears and all(type(m) is BatchInvariantLinear for m in noise_linears)
    assert all(hasattr(m, "_fsdp_wrap_name") for m in vh_linears + noise_linears)
    assert all(
        type(m) is torch.nn.Linear
        for m in (
            *baseline_rl.value_head.modules(),
            *baseline_rl.noise_head.modules(),
        )
        if isinstance(m, torch.nn.Linear)
    )


@_requires_batch_invariant_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_openpi_action_expert_batch_invariant_ffn_and_adarms(dtype):
    pytest.importorskip("triton")
    from rlinf.models.embodiment.openpi.modules.batch_invariant import (
        batch_invariant_linear,
        batch_invariant_rms_var,
        replace_linear_modules,
    )
    from rlinf.models.embodiment.openpi.modules.gemma import FeedForward, RMSNorm

    previous_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        torch.manual_seed(0)
        ffn = FeedForward(64, 128, linear_fn=batch_invariant_linear).to(
            device="cuda", dtype=dtype
        )
        ref_ffn = FeedForward(64, 128).to(device="cuda", dtype=dtype)
        ref_ffn.load_state_dict(ffn.state_dict())

        x = torch.randn(16, 10, 64, device="cuda", dtype=dtype)
        with torch.no_grad():
            full_out = ffn(x)
            for micro in (2, 4, 8):
                split_out = torch.cat([ffn(part) for part in x.split(micro)])
                torch.testing.assert_close(split_out, full_out, rtol=0, atol=0)

        if dtype == torch.float32:
            x_act = x[:4].clone().requires_grad_()
            x_ref = x[:4].clone().requires_grad_()
            out_act = ffn(x_act)
            out_ref = ref_ffn(x_ref)
            torch.testing.assert_close(out_act, out_ref, rtol=5e-5, atol=5e-6)
            grad = torch.randn_like(out_act)
            out_act.backward(grad)
            out_ref.backward(grad)
            torch.testing.assert_close(x_act.grad, x_ref.grad, rtol=5e-5, atol=5e-6)
            torch.testing.assert_close(
                ffn.w_gating.grad, ref_ffn.w_gating.grad, rtol=5e-5, atol=5e-6
            )
            torch.testing.assert_close(
                ffn.w_linear.grad, ref_ffn.w_linear.grad, rtol=5e-5, atol=5e-6
            )

        norm = replace_linear_modules(RMSNorm(64, adaptive=True)).to(
            device="cuda", dtype=dtype
        )
        norm.rms_var_fn = batch_invariant_rms_var
        with torch.no_grad():
            norm.ada_modulation.weight.normal_(std=0.02)
            norm.ada_modulation.bias.normal_(std=0.02)
            cond = torch.randn(16, 64, device="cuda", dtype=dtype)
            full_norm, full_gate = norm(x, cond)
            for micro in (2, 4, 8):
                pieces = [
                    norm(x[i : i + micro], cond[i : i + micro])
                    for i in range(0, 16, micro)
                ]
                torch.testing.assert_close(
                    torch.cat([p[0] for p in pieces]), full_norm, rtol=0, atol=0
                )
                torch.testing.assert_close(
                    torch.cat([p[1] for p in pieces]), full_gate, rtol=0, atol=0
                )
    finally:
        torch.set_float32_matmul_precision(previous_precision)


@_requires_batch_invariant_cuda
def test_batch_invariant_linear_non_current_cuda_device():
    pytest.importorskip("triton")
    if torch.cuda.device_count() < 2:
        pytest.skip("requires at least 2 CUDA GPUs")
    from rlinf.models.embodiment.openpi.modules.batch_invariant import (
        BatchInvariantLinear,
    )

    previous_device = torch.cuda.current_device()
    try:
        torch.cuda.set_device(0)
        target = torch.device("cuda:1")
        layer = BatchInvariantLinear(
            64, 128, bias=True, device=target, dtype=torch.bfloat16
        )
        x = torch.randn(
            4, 5, 64, device=target, dtype=torch.bfloat16, requires_grad=True
        )
        x_ref = x.detach().clone().requires_grad_()
        out = layer(x)
        expected = torch.nn.functional.linear(
            x_ref, layer.weight.detach(), layer.bias.detach()
        )
        assert out.device == target
        assert torch.cuda.current_device() == 0
        torch.testing.assert_close(out.detach(), expected.detach())
        grad = torch.randn_like(out)
        out.backward(grad)
        expected.backward(grad)
        assert x.grad is not None and x.grad.device == target
        torch.testing.assert_close(x.grad, x_ref.grad)
    finally:
        torch.cuda.set_device(previous_device)


@_requires_batch_invariant_cuda
@pytest.mark.parametrize("pi05", [True, False])
def test_openpi_pi0_and_pi0rl_batch_invariant_gpu_parity(pi05, monkeypatch):
    pytest.importorskip("triton")
    from rlinf.models.embodiment.openpi.modules import utils as openpi_utils
    from rlinf.models.embodiment.openpi.modules.model import Observation
    from rlinf.models.embodiment.openpi.pi0 import Pi0
    from rlinf.models.embodiment.openpi.pi0_config import Pi0Config
    from rlinf.models.embodiment.openpi.tasks.rl import Pi0RL, Pi0RLConfig

    monkeypatch.setattr(openpi_utils, "_torch_compile_enabled", True)

    torch.manual_seed(0)
    cfg = Pi0Config(
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        pi05=pi05,
        action_horizon=4,
        max_token_len=16,
        dtype="bfloat16",
        batch_invariant_ops=True,
    )

    def _make_obs(batch_size: int) -> Observation:
        img = torch.randn(batch_size, 224, 224, 3, device="cuda", dtype=torch.float32)
        mask = torch.ones(batch_size, device="cuda", dtype=torch.bool)
        return Observation(
            images={
                "base_0_rgb": img,
                "left_wrist_0_rgb": img.flip(2),
                "right_wrist_0_rgb": torch.zeros_like(img),
            },
            image_masks={
                "base_0_rgb": mask,
                "left_wrist_0_rgb": mask,
                "right_wrist_0_rgb": torch.zeros_like(mask),
            },
            state=torch.randn(batch_size, cfg.action_dim, device="cuda"),
            tokenized_prompt=torch.randint(
                1, 64, (batch_size, cfg.max_token_len), device="cuda"
            ),
            tokenized_prompt_mask=torch.ones(
                batch_size, cfg.max_token_len, device="cuda", dtype=torch.bool
            ),
        )

    def _slice_obs(obs: Observation, sl: slice) -> Observation:
        return Observation(
            images={k: v[sl] for k, v in obs.images.items()},
            image_masks={k: v[sl] for k, v in obs.image_masks.items()},
            state=obs.state[sl],
            tokenized_prompt=obs.tokenized_prompt[sl],
            tokenized_prompt_mask=obs.tokenized_prompt_mask[sl],
        )

    def _init_nonzero_heads(mod: torch.nn.Module) -> None:
        # Pi0 initializes img.head and ada_modulation to zero; populate them so
        # SigLIP, PaliGemma, and action-expert layers contribute non-zero signal.
        with torch.no_grad():
            if mod.img.head is not None:
                torch.nn.init.normal_(mod.img.head.weight, std=0.02)
                torch.nn.init.normal_(mod.img.head.bias, std=0.02)
            for submodule in mod.modules():
                if hasattr(submodule, "ada_modulation"):
                    torch.nn.init.normal_(submodule.ada_modulation.weight, std=0.02)
                    torch.nn.init.normal_(submodule.ada_modulation.bias, std=0.02)

    # 1. Full Pi0 compute_loss cross-batch invariance (B=4 vs B=2+2 and B=1x4).
    pi0 = Pi0(cfg).to(device="cuda")
    _init_nonzero_heads(pi0)
    pi0.to_bfloat16_for_selected_params("bfloat16")
    pi0.eval()
    obs = _make_obs(4)
    actions = torch.randn(4, cfg.action_horizon, cfg.action_dim, device="cuda")
    noise = torch.randn_like(actions)
    time = torch.full((4,), 0.5, device="cuda")
    with torch.no_grad():
        full_loss = pi0.compute_loss(obs, actions, noise=noise, time=time, train=False)
        for micro in (2, 1):
            split_loss = torch.cat(
                [
                    pi0.compute_loss(
                        _slice_obs(obs, slice(i, i + micro)),
                        actions[i : i + micro],
                        noise=noise[i : i + micro],
                        time=time[i : i + micro],
                        train=False,
                    )
                    for i in range(0, 4, micro)
                ]
            )
            torch.testing.assert_close(split_loss, full_loss, rtol=0, atol=0)

    # 2. Full Pi0RL rollout (eval, B=4) vs actor replay (train, micro-batch B=2).
    rl_cfg = Pi0RLConfig(
        add_value_head=True,
        noise_method="flow_noise",
        joint_logprob=True,
        train_expert_only=False,
        value_after_vlm=pi05,
    )
    pi0_rl = Pi0RL(
        cfg, num_steps=2, action_env_dim=7, action_chunk=4, rl_cfg=rl_cfg
    ).to(device="cuda")
    _init_nonzero_heads(pi0_rl)
    pi0_rl._input_transform_fn = lambda sample: sample
    pi0_rl._output_transform_fn = lambda sample: sample
    pi0_rl.to_bfloat16_for_selected_params("bfloat16")
    pi0_rl.eval()
    with torch.no_grad():
        _, rollout = pi0_rl._predict_train(
            obs, noise=noise, rng=None, compute_values=True
        )

    pi0_rl.train()
    actor_logprobs = []
    actor_values = []
    pi0_rl.zero_grad(set_to_none=True)
    for i in (0, 2):
        sl = slice(i, i + 2)
        sub_obs = _slice_obs(obs, sl)
        forward_inputs = {
            "chains": rollout["forward_inputs"]["chains"][sl],
            "denoise_inds": rollout["forward_inputs"]["denoise_inds"][sl],
        }
        # Supply the prebuilt Observation directly so this tests model parity, not transforms.
        pi0_rl._observation_from_forward_inputs = lambda _fi, _o=sub_obs, **_: _o
        out = pi0_rl.default_forward(forward_inputs, compute_values=True)
        actor_logprobs.append(out["logprobs"].detach())
        actor_values.append(out["values"].detach())
        if i == 0:
            (out["logprobs"].sum() + out["values"].sum()).backward()

    recomputed_logprobs = torch.cat(actor_logprobs, dim=0)
    recomputed_values = torch.cat(actor_values, dim=0)
    torch.testing.assert_close(
        recomputed_logprobs, rollout["prev_logprobs"], rtol=0, atol=0
    )
    torch.testing.assert_close(
        recomputed_values, rollout["prev_values"].squeeze(-1), rtol=0, atol=0
    )
    # Verify backward succeeds with finite gradients across SigLIP, PaliGemma, and Action Expert.
    for param in (
        pi0_rl.img.stem.weight,
        pi0_rl.img.encoder.layers[0].attn.in_proj_weight,
        pi0_rl.llm.layers[0].mlps[0].w_linear,
        pi0_rl.llm.layers[0].mlps[1].w_linear,
        pi0_rl.action_out_proj.weight,
    ):
        assert param.grad is not None and torch.isfinite(param.grad).all()
        assert param.grad.abs().sum() > 0


def _reference_space_time_attention(attention, tokens, frame_mask):
    """Compute S(TV) with explicit frame, patch, and head indexing."""
    batch_size, num_frames, num_patches, width = tokens.shape
    num_heads = attention.num_heads
    head_dim = width // num_heads
    projected = tokens @ attention.in_proj_weight.T + attention.in_proj_bias
    queries, keys, values = projected.chunk(3, dim=-1)
    temporal_values = torch.zeros_like(tokens)
    mixed_values = torch.zeros_like(tokens)
    for batch in range(batch_size):
        for frame_index in range(num_frames):
            valid_times = [
                past
                for past in range(frame_index + 1)
                if frame_mask[batch, past] or past == frame_index
            ]
            for patch_index in range(num_patches):
                for head in range(num_heads):
                    channels = slice(head * head_dim, (head + 1) * head_dim)
                    query = queries[batch, frame_index, patch_index, channels]
                    scores = torch.stack(
                        [
                            query @ keys[batch, past, patch_index, channels]
                            for past in valid_times
                        ]
                    ) / math.sqrt(head_dim)
                    weights = scores.softmax(dim=0)
                    temporal_values[batch, frame_index, patch_index, channels] = sum(
                        weight * values[batch, past, patch_index, channels]
                        for weight, past in zip(weights, valid_times)
                    )
        for frame_index in range(num_frames):
            for patch_index in range(num_patches):
                for head in range(num_heads):
                    channels = slice(head * head_dim, (head + 1) * head_dim)
                    query = queries[batch, frame_index, patch_index, channels]
                    scores = torch.stack(
                        [
                            query @ keys[batch, frame_index, other, channels]
                            for other in range(num_patches)
                        ]
                    ) / math.sqrt(head_dim)
                    weights = scores.softmax(dim=0)
                    mixed_values[batch, frame_index, patch_index, channels] = sum(
                        weights[other]
                        * temporal_values[batch, frame_index, other, channels]
                        for other in range(num_patches)
                    )
    return mixed_values @ attention.out_proj.weight.T + attention.out_proj.bias


def test_siglip_attention_matches_space_time_reference():
    from rlinf.models.embodiment.openpi.modules.short_memory import (
        factorized_space_time_attention,
    )

    torch.manual_seed(0)
    batch_size, num_frames, num_patches, width, num_heads = 3, 3, 2, 4, 2
    attention = torch.nn.MultiheadAttention(width, num_heads).double().eval()
    torch.nn.init.normal_(attention.in_proj_bias)
    torch.nn.init.normal_(attention.out_proj.bias)
    tokens = torch.randn(
        batch_size, num_frames, num_patches, width, dtype=torch.float64
    )
    frame_mask = torch.tensor([[False, True, True], [True, True, True], [False] * 3])

    with torch.no_grad():
        expected = _reference_space_time_attention(attention, tokens, frame_mask)
        actual = factorized_space_time_attention(attention, tokens, frame_mask)

    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)


def test_siglip_time_encoding_preserves_timestamp_precision():
    from rlinf.models.embodiment.openpi.modules.short_memory import (
        fixed_relative_time_encoding,
    )

    block = Encoder1DBlock(dim=32, num_heads=2).eval()
    for parameter in block.parameters():
        torch.nn.init.zeros_(parameter)
    tokens = torch.zeros(1, 3, 2, 32, dtype=torch.bfloat16)
    time_offsets = torch.tensor([[-24.57, -0.12345, 0.0]])

    actual = block(
        tokens,
        frame_mask=torch.ones(1, 3, dtype=torch.bool),
        time_offsets=time_offsets,
    )
    expected = fixed_relative_time_encoding(time_offsets, 32).to(tokens.dtype)
    torch.testing.assert_close(
        actual, expected[:, :, None].expand_as(tokens).float(), rtol=0, atol=0
    )


def test_openpi_prefix_preserves_camera_inputs(siglip_with_history):
    from rlinf.models.embodiment.openpi.pi0 import Pi0

    vision = siglip_with_history.eval()
    masks = {
        "base_0_rgb": torch.tensor([[False, True, True], [False, False, True]]),
        "left_wrist_0_rgb": torch.tensor([[False, False, True]] * 2),
        "right_wrist_0_rgb": torch.zeros(2, 3, dtype=torch.bool),
    }
    observation = Observation(
        images={key: torch.randn(2, 3, 224, 224, 3) for key in masks},
        image_masks=masks,
        state=torch.zeros(2, 8),
        history_time_offsets=torch.tensor([[-0.2, -0.1, 0.0]] * 2),
    )
    policy = SimpleNamespace(
        img=vision, _config=SimpleNamespace(short_memory=True), pcd=False
    )
    policy.embed_images = Pi0.embed_images.__get__(policy)
    with torch.no_grad():
        expected = torch.cat(
            [
                vision(
                    observation.images[name],
                    frame_mask=mask,
                    time_offsets=observation.history_time_offsets,
                )[0]
                for name, mask in masks.items()
            ],
            dim=1,
        )
        decisions = []

        def record_decision(module, args, kwargs):
            decisions.append(kwargs["current_only"])

        handle = vision.register_forward_pre_hook(record_decision, with_kwargs=True)
        features = policy.embed_images(observation)
        handle.remove()
        observation.images = {}
        observation.image_masks = {}
        actual, input_mask, _ = Pi0.embed_prefix(
            policy, observation, image_features=features
        )

    assert decisions == [False, True, True]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    expected_mask = torch.cat(
        [mask[:, -1:].expand(-1, 49) for mask in masks.values()], dim=1
    )
    torch.testing.assert_close(input_mask, expected_mask)


@pytest.mark.parametrize("num_frames", [3, 8])
def test_siglip_checkpoint_preserves_outputs_and_gradients(
    siglip_with_history, num_frames
):
    vision = siglip_with_history.train()
    reference = copy.deepcopy(vision)
    vision.encoder.gradient_checkpointing = True
    images = torch.randn(3, num_frames, 224, 224, 3, requires_grad=True)
    frame_mask = torch.ones(3, num_frames, dtype=torch.bool)
    frame_mask[0, :-1] = False
    frame_mask[1, 0] = False
    time_offsets = torch.arange(1 - num_frames, 1).float().expand(3, -1)
    calls = []

    def record_call(module, args):
        calls.append((module, args[0].ndim))

    owners = [vision, vision.stem, vision.encoder, *vision.encoder.layers]
    handles = [owner.register_forward_pre_hook(record_call) for owner in owners]
    tokens, _ = vision(images, frame_mask=frame_mask, time_offsets=time_offsets)
    for handle in handles:
        handle.remove()

    # Mixed histories must preserve the vision encoder's module boundaries.
    assert calls == list(zip(owners, [5, 4, 4, 4, 4, 3]))
    assert tokens.shape == (3, 49, vision.width)
    assert torch.isfinite(tokens).all()
    changed_padding = images.detach().clone()
    changed_padding[~frame_mask] = torch.randn_like(changed_padding[~frame_mask]) * 100
    with torch.no_grad():
        current_only = vision(images[:1, -1])[0]
        torch.testing.assert_close(tokens[:1], current_only, rtol=1e-5, atol=1e-5)
        changed_tokens, _ = vision(
            changed_padding,
            frame_mask=frame_mask,
            time_offsets=time_offsets,
        )
    torch.testing.assert_close(changed_tokens, tokens, rtol=0, atol=0)

    reference_images = images.detach().clone().requires_grad_()
    reference_tokens, _ = reference(
        reference_images, frame_mask=frame_mask, time_offsets=time_offsets
    )
    torch.testing.assert_close(tokens, reference_tokens, rtol=0, atol=0)
    recomputed = []
    handles = [
        layer.register_forward_pre_hook(lambda module, args: recomputed.append(module))
        for layer in vision.encoder.layers
    ]
    upstream_gradient = torch.randn_like(tokens)
    (tokens * upstream_gradient).sum().backward()
    for handle in handles:
        handle.remove()
    (reference_tokens * upstream_gradient).sum().backward()
    assert set(recomputed) == set(vision.encoder.layers)
    torch.testing.assert_close(images.grad, reference_images.grad)
    reference_parameters = dict(reference.named_parameters())
    for name, parameter in vision.named_parameters():
        assert parameter.grad is not None, name
        torch.testing.assert_close(parameter.grad, reference_parameters[name].grad)
    assert torch.isfinite(images.grad).all()
    assert torch.count_nonzero(images.grad[~frame_mask]) == 0
    assert images.grad[1, 1:-1].abs().sum() > 0
    assert vision.stem.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("missing", ["frame_mask", "time_offsets"])
def test_siglip_history_requires_mask_and_time(siglip_with_history, missing):
    inputs = {
        "frame_mask": torch.ones(1, 3, dtype=torch.bool),
        "time_offsets": torch.tensor([[-2.0, -1.0, 0.0]]),
    }
    inputs.pop(missing)
    with pytest.raises(ValueError, match="must be provided together"):
        siglip_with_history(torch.randn(1, 3, 224, 224, 3), **inputs)


def test_siglip_temporal_attention_is_causal():
    torch.manual_seed(0)
    block = Encoder1DBlock(dim=32, num_heads=2).eval()
    tokens = torch.randn(1, 4, 3, 32)
    frame_mask = torch.ones(1, 4, dtype=torch.bool)
    time_offsets = torch.tensor([[-3.0, -2.0, -1.0, 0.0]])
    changed_tokens = tokens.clone()
    changed_tokens[:, -1] += torch.randn_like(changed_tokens[:, -1]) * 100

    with torch.no_grad():
        original = block(tokens, frame_mask=frame_mask, time_offsets=time_offsets)
        changed = block(
            changed_tokens, frame_mask=frame_mask, time_offsets=time_offsets
        )

    torch.testing.assert_close(changed[:, :-1], original[:, :-1], rtol=0, atol=0)
    assert not torch.allclose(changed[:, -1], original[:, -1])


def test_openpi_augmentation_aligns_history_frames():
    generator = torch.Generator().manual_seed(0)
    image_keys = ("base_0_rgb", "left_wrist_0_rgb")
    images = {
        key: torch.rand(2, 16, 16, 3, generator=generator) * 2 - 1 for key in image_keys
    }
    time_offsets = torch.tensor([[-2.0, -1.0, 0.0]]).expand(2, -1)
    current = Observation(images=images, image_masks={}, state=torch.zeros(2, 8))
    history = Observation(
        images={
            key: image[:, None].expand(-1, 3, -1, -1, -1)
            for key, image in images.items()
        },
        image_masks={},
        state=current.state,
        history_time_offsets=time_offsets,
    )
    outputs = [
        preprocess_observation(
            observation,
            train=True,
            image_keys=image_keys,
            image_resolution=(16, 16),
            rng=torch.Generator().manual_seed(7),
        )
        for observation in (current, history)
    ]

    for key in image_keys:
        expected = outputs[0].images[key][:, None].expand_as(outputs[1].images[key])
        torch.testing.assert_close(outputs[1].images[key], expected, rtol=0, atol=0)
    torch.testing.assert_close(outputs[1].history_time_offsets, time_offsets)


def test_hf_rollout_merges_nested_observations():
    from rlinf.workers.rollout.hf.huggingface_worker import MultiStepRolloutWorker

    def observation(values):
        values = torch.tensor(values, dtype=torch.float32)
        return {
            "states": values[:, None],
            "task_descriptions": [f"task {value}" for value in values.tolist()],
            "history": {
                "main_images": values[:, None, None, None, None].expand(-1, 3, 2, 2, 3),
                "wrist_images": (values + 10)[:, None, None, None, None].expand(
                    -1, 3, 2, 2, 3
                ),
                "frame_mask": torch.tensor([[False, True, True]] * len(values)),
                "time_offsets": torch.tensor([[0.0, -0.1, 0.0]] * len(values)),
            },
        }

    first, second, terminal = observation([1, 2]), observation([3]), observation([7])
    worker = object.__new__(MultiStepRolloutWorker)
    merged = worker._merge_obs_batches(
        [
            {"obs": first, "final_obs": None},
            {"obs": second, "final_obs": terminal, "eval_epoch_done": True},
        ]
    )

    expected = observation([1, 2, 3])
    expected_terminal = observation([1, 2, 7])
    for key in ("states", "history"):
        torch.testing.assert_close(merged["obs"][key], expected[key])
        torch.testing.assert_close(merged["final_obs"][key], expected_terminal[key])
    assert merged["obs"]["task_descriptions"] == expected["task_descriptions"]
    assert (
        merged["final_obs"]["task_descriptions"]
        == expected_terminal["task_descriptions"]
    )
    assert merged["eval_epoch_done"] is True


def test_openpi_env_io_reads_history():
    from rlinf.models.embodiment.openpi.env_io import EnvIO
    from rlinf.models.embodiment.openpi.pi0_config import Pi0Config

    def frame_transform(sample):
        return {
            "image": {
                "base_0_rgb": sample["observation/image"],
                "left_wrist_0_rgb": sample["observation/wrist_image"],
            },
            "image_mask": {"base_0_rgb": True, "left_wrist_0_rgb": True},
            "state": sample["observation/state"],
            "prompt": sample["prompt"],
        }

    tokenized_prompts = []

    def sample_transform(sample):
        tokenized_prompts.append(sample.pop("prompt"))
        sample["tokenized_prompt"] = np.array([1, 2])
        sample["tokenized_prompt_mask"] = np.array([True, True])
        return sample

    adapter = EnvIO()
    adapter._config = Pi0Config(short_memory=True)
    adapter.config_name = "pi05_libero"
    adapter.state_indices = ()
    adapter.device = torch.device("cpu")
    adapter._frame_transform = frame_transform
    adapter._sample_transform = sample_transform
    images = torch.arange(6, dtype=torch.float32).reshape(2, 3, 1, 1, 1)
    history = {
        "main_images": images.expand(-1, -1, 2, 2, 3),
        "wrist_images": (images + 10).expand(-1, -1, 2, 2, 3),
        "frame_mask": torch.tensor([[False, True, True], [False, False, True]]),
        "time_offsets": torch.tensor([[0.0, -0.1, 0.0], [0.0, 0.0, 0.0]]),
    }
    states = torch.arange(8, dtype=torch.float32).reshape(2, 4)

    observation = adapter._history_to_observation(
        {
            "history": history,
            "states": states,
            "task_descriptions": ["first task", "second task"],
        }
    )

    assert sorted(tokenized_prompts) == ["first task", "second task"]
    torch.testing.assert_close(observation.images["base_0_rgb"], history["main_images"])
    torch.testing.assert_close(
        observation.images["left_wrist_0_rgb"], history["wrist_images"]
    )
    for mask in observation.image_masks.values():
        torch.testing.assert_close(mask, history["frame_mask"])
    torch.testing.assert_close(observation.state, states)
    torch.testing.assert_close(
        observation.history_time_offsets, history["time_offsets"]
    )


def test_openpi_env_io_dispatches_per_env_pipelines_by_env_name():
    from rlinf.models.embodiment.openpi.env_io import EnvIO
    from rlinf.models.embodiment.openpi.pi0_config import Pi0Config

    adapter = EnvIO()
    adapter._config = Pi0Config()
    adapter.config_name = "pi05_libero"
    adapter.action_chunk = 4
    adapter.state_indices = ()
    adapter.device = torch.device("cpu")

    class _ScaleInput:
        def __init__(self, scale: float):
            self.scale = scale

        def __call__(self, sample):
            return {
                **sample,
                "state": np.asarray(sample["observation/state"]) * self.scale,
            }

    class _SliceOutput:
        def __init__(self, width: int):
            self.width = width

        def __call__(self, outputs):
            return {
                **outputs,
                "actions": np.asarray(outputs["actions"])[..., : self.width],
            }

    adapter.setup_transforms([_ScaleInput(1.0)], [_SliceOutput(7)])
    adapter.register_env_io(
        "libero",
        config_name="pi05_libero",
        action_env_dim=7,
        transforms=[_ScaleInput(2.0)],
        output_transforms=[_SliceOutput(7)],
    )
    adapter.register_env_io(
        "robodojo",
        config_name="pi05_aloha_robotwin",
        action_env_dim=14,
        transforms=[_ScaleInput(3.0)],
        output_transforms=[_SliceOutput(14)],
    )

    state = torch.ones(2, 8)
    model_actions = torch.zeros(2, 4, 32)
    sample = {"observation/state": state, "prompt": ["a", "b"]}
    assert adapter.input_transform(sample, env_name="libero")["state"].eq(2.0).all()
    assert adapter.input_transform(sample, env_name="robodojo")["state"].eq(3.0).all()
    assert adapter.decode_actions(model_actions, state, env_name="libero").shape == (
        2,
        4,
        7,
    )
    assert adapter.decode_actions(model_actions, state, env_name="robodojo").shape == (
        2,
        4,
        14,
    )
    assert adapter._env_io("libero").action_env_dim == 7
    assert adapter._env_io("robodojo").action_env_dim == 14
    with pytest.raises(KeyError, match="unknown"):
        adapter._env_io("unknown")


def _stub_openpi_tokenizer(monkeypatch):
    class _DummyTokenizer:
        def __init__(self, max_len: int = 200):
            self._max_len = max_len

        def tokenize(self, prompt: str, state=None):
            del prompt, state
            tokens = np.zeros((self._max_len,), dtype=np.int64)
            mask = np.zeros((self._max_len,), dtype=bool)
            tokens[0], mask[0] = 1, True
            return tokens, mask

    monkeypatch.setattr(
        "rlinf.models.embodiment.openpi.transforms.tokenizer.PaligemmaTokenizer",
        _DummyTokenizer,
    )


def test_openpi_shared_network_slices_each_env_action(monkeypatch):
    _stub_openpi_tokenizer(monkeypatch)
    from rlinf.models.embodiment.openpi import _shared_openpi_model_overrides
    from rlinf.models.embodiment.openpi.pi0_config import Pi0Config
    from rlinf.models.embodiment.openpi.transforms import core as transforms
    from rlinf.models.embodiment.openpi.transforms.pipeline import (
        build_openpi_transforms,
    )

    shared_cfg = Pi0Config(
        pi05=True,
        action_dim=32,
        action_horizon=10,
        discrete_state_input=True,
    )
    fake_model = SimpleNamespace(
        pi05=True,
        action_dim=shared_cfg.action_dim,
        action_horizon=shared_cfg.action_horizon,
        _config=shared_cfg,
    )
    # Omitting openpi.discrete_state_input leaves each TrainConfig's default intact.
    default_overrides = _shared_openpi_model_overrides(
        fake_model, OmegaConf.create({"openpi": {}})
    )
    assert "discrete_state_input" not in default_overrides

    shared_overrides = _shared_openpi_model_overrides(
        fake_model, OmegaConf.create({"openpi": {"discrete_state_input": True}})
    )
    assert shared_overrides["discrete_state_input"] is True

    envs = (
        ("libero", "pi05_libero", 8, 7, None),
        ("robodojo", "pi05_aloha_robotwin", 14, 14, {"adapt_to_pi": False}),
        ("robolab", "pi05_droid_robolab", 8, 8, None),
    )
    image = np.zeros((224, 224, 3), dtype=np.uint8)
    for _name, config_name, state_dim, action_dim, data_kwargs in envs:
        inputs, outputs = build_openpi_transforms(
            "",
            config_name,
            data_kwargs=data_kwargs,
            model_overrides=shared_overrides,
            use_model_path_assets=False,
        )
        state = np.zeros(state_dim, dtype=np.float32)
        wrist = (
            np.zeros((2, 224, 224, 3), dtype=np.uint8)
            if config_name == "pi05_aloha_robotwin"
            else image
        )
        encoded = transforms.compose(inputs)(
            {
                "observation/image": image,
                "observation/wrist_image": wrist,
                "observation/state": state,
                "prompt": "pick up the object",
            }
        )
        assert "tokenized_prompt" in encoded
        decoded = transforms.compose(outputs)(
            {
                "actions": np.zeros((shared_cfg.action_horizon, shared_cfg.action_dim)),
                "state": state,
            }
        )
        assert decoded["actions"].shape == (shared_cfg.action_horizon, action_dim)


def _make_model(*, prefix_seq_len: int = 5) -> RLTTokenTransformer:
    torch.manual_seed(0)
    return RLTTokenTransformer(
        input_dim=8,
        embed_dim=8,
        prefix_seq_len=prefix_seq_len,
        num_layers=1,
        num_heads=2,
        dropout_rate=0.0,
    )


def test_decoder_causal_mask_blocks_future_teacher_targets():
    model = _make_model()
    model.eval()
    rl_tokens = torch.randn(1, 1, model.embed_dim)
    targets = torch.randn(1, model.prefix_seq_len, model.input_dim)

    changed_targets = targets.clone()
    changed_targets[:, 2:] += 100.0

    original_output = model.decode(rl_tokens, targets)
    changed_output = model.decode(rl_tokens, changed_targets)

    # target[2:] enters decoder positions 3+, so positions 0..2 must not
    # change when causal attention prevents access to future positions.
    torch.testing.assert_close(
        original_output[:, :3],
        changed_output[:, :3],
        rtol=1e-6,
        atol=1e-6,
    )
    assert not torch.allclose(original_output[:, 3:], changed_output[:, 3:])


def test_loss_masks_trailing_padding():
    model = _make_model(prefix_seq_len=4)
    model.eval()
    prefix_embs = torch.randn(2, 4, model.input_dim)
    mask = torch.tensor(
        [
            [True, True, False, False],
            [True, True, True, False],
        ]
    )

    loss, _ = model.loss(prefix_embs, mask)
    reconstructed, _ = model.reconstruct(prefix_embs, mask)
    valid = mask.unsqueeze(-1).to(dtype=torch.float32)
    expected_loss = (
        torch.square(reconstructed.float() - prefix_embs.float()) * valid
    ).sum() / (valid.sum() * model.input_dim)
    torch.testing.assert_close(loss, expected_loss)

    changed_padding = prefix_embs.clone()
    changed_padding[~mask] += 1000.0
    changed_loss, _ = model.loss(changed_padding, mask)
    torch.testing.assert_close(loss, changed_loss, rtol=1e-5, atol=1e-5)


def test_reconstruct_output_shape_matches_prefix_embeddings():
    model = _make_model(prefix_seq_len=4)
    prefix_embs = torch.randn(3, 4, model.input_dim)

    reconstructed, _ = model.reconstruct(prefix_embs)

    assert reconstructed.shape == prefix_embs.shape


def test_reconstruct_detaches_targets_but_trains_encoder_and_decoder():
    model = _make_model(prefix_seq_len=4)
    prefix_embs = torch.randn(2, 4, model.input_dim, requires_grad=True)

    loss, _ = model.loss(prefix_embs)
    loss.backward()

    assert prefix_embs.grad is None
    encoder_grad_norm = sum(
        parameter.grad.abs().sum().item()
        for parameter in model.encoder.parameters()
        if parameter.grad is not None
    )
    decoder_grad_norm = sum(
        parameter.grad.abs().sum().item()
        for parameter in model.decoder.parameters()
        if parameter.grad is not None
    )
    assert encoder_grad_norm > 0
    assert decoder_grad_norm > 0


class _FakeValueExpert:
    def __init__(self, image_emb, lang_emb):
        self.image_emb = image_emb
        self.lang_emb = lang_emb

    def embed_image(self, image):
        return self.image_emb.to(device=image.device)

    def embed_language_tokens(self, tokens):
        return self.lang_emb.to(device=tokens.device)


def _load_value_critic_model(monkeypatch):
    value_model_dir = (
        Path(__file__).resolve().parents[2]
        / "rlinf/models/embodiment/value_model/recap"
    )
    package_name = "value_model_under_test"
    package = ModuleType(package_name)
    package.__path__ = [str(value_model_dir)]
    monkeypatch.setitem(sys.modules, package_name, package)

    module_name = f"{package_name}.modeling_critic"
    spec = importlib.util.spec_from_file_location(
        module_name,
        value_model_dir / "modeling_critic.py",
    )
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, module_name, module)
    spec.loader.exec_module(module)
    return module.ValueCriticModel


def test_value_model_does_not_rescale_gemma3_language_embeddings(monkeypatch):
    """Gemma3 embed_tokens already applies sqrt(hidden_size) internally."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("transformers.Gemma3ForCausalLM")

    ValueCriticModel = _load_value_critic_model(monkeypatch)

    hidden_size = 4
    image_emb = torch.zeros(1, 2, hidden_size)
    lang_emb = torch.arange(12, dtype=torch.float32).reshape(1, 3, hidden_size)

    model = SimpleNamespace(
        gradient_checkpointing_enabled=False,
        training=False,
        value_expert=_FakeValueExpert(image_emb=image_emb, lang_emb=lang_emb),
        _apply_checkpoint=lambda func, *args: func(*args),
    )

    prefix_embs, prefix_pad_masks = ValueCriticModel.embed_prefix(
        model,
        images=[torch.empty(1, 3, 8, 8)],
        img_masks=[torch.tensor([True])],
        lang_tokens=torch.tensor([[1, 2, 3]]),
        lang_masks=torch.tensor([[True, True, False]]),
    )

    torch.testing.assert_close(prefix_embs[:, 2:], lang_emb)
    torch.testing.assert_close(
        prefix_pad_masks,
        torch.tensor([[True, True, True, True, False]]),
    )


_STARVLA_UTILS_DIR = (
    Path(__file__).resolve().parents[2] / "rlinf/models/embodiment/starvla/utils"
)
_FRANKA_ACTION_STATS = {
    "q01": [-0.5] * 7,
    "q99": [0.5] * 7,
    "min": [-1.0] * 7,
    "max": [1.0] * 7,
    "mask": [True] * 6 + [False],
}


def _load_starvla_util(name: str) -> ModuleType:
    # The starvla package __init__ imports starVLA, which only its venv has.
    spec = importlib.util.spec_from_file_location(
        f"starvla_{name}_under_test", _STARVLA_UTILS_DIR / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def starvla_preprocessing(monkeypatch):
    from PIL import Image

    image_tools = ModuleType("deployment.model_server.tools.image_tools")
    image_tools.to_pil_preserve = lambda views: [
        Image.fromarray(np.asarray(view.cpu() if torch.is_tensor(view) else view))
        for view in views
    ]
    trainer_tools = ModuleType("starVLA.training.trainer_utils.trainer_tools")
    trainer_tools.resize_images = lambda images, target_size: images
    monkeypatch.setitem(sys.modules, image_tools.__name__, image_tools)
    monkeypatch.setitem(sys.modules, trainer_tools.__name__, trainer_tools)
    root = "starvla_preprocessing_under_test"
    for suffix, directory in (
        ("", _STARVLA_UTILS_DIR.parent),
        (".utils", _STARVLA_UTILS_DIR),
        (".action_heads", _STARVLA_UTILS_DIR.parent / "action_heads"),
    ):
        package = ModuleType(root + suffix)
        package.__path__ = [str(directory)]
        monkeypatch.setitem(sys.modules, package.__name__, package)
    try:
        yield SimpleNamespace(
            data=importlib.import_module(root + ".utils.data_pipeline"),
            vlm=importlib.import_module(root + ".utils.vlm_preprocess"),
            oft=importlib.import_module(root + ".action_heads.oft"),
        )
    finally:
        for name in list(sys.modules):
            if name.startswith(root + "."):
                sys.modules.pop(name, None)


def test_starvla_device_views_match_host_clipping(starvla_preprocessing):
    images = torch.linspace(-20, 300, 2 * 4 * 5 * 3).reshape(2, 4, 5, 3)
    obs = {"main_images": images, "task_descriptions": ["pick", "place"]}
    kwargs = {
        "state_adapter_name": "none",
        "prepare_state_tensor": None,
        "include_state": False,
    }
    host = starvla_preprocessing.data.build_examples_from_env_obs(obs, **kwargs)
    device = starvla_preprocessing.data.build_examples_from_env_obs(
        obs, image_device="cpu", **kwargs
    )
    for expected, actual in zip(host, device):
        np.testing.assert_array_equal(
            actual["image"][0].numpy(), np.asarray(expected["image"][0])
        )
        assert actual["lang"] == expected["lang"]


def test_starvla_prompt_cache_uses_each_processors_template(starvla_preprocessing):
    class Processor:
        def __init__(self, prefix):
            self.prefix = prefix

        def apply_chat_template(self, conversation, **kwargs):
            return self.prefix + conversation[0]["content"][-1]["text"]

        def __call__(self, *, text, images, **kwargs):
            return {"input_ids": torch.tensor([[ord(prompt[0])] for prompt in text])}

    examples = [{"image": [torch.zeros(4, 5, 3, dtype=torch.uint8)], "lang": "pick"}]
    first, second = Processor("A"), Processor("B")
    for processor in (first, second, first):
        result = starvla_preprocessing.vlm.build_device_vlm_inputs(
            SimpleNamespace(), examples, SimpleNamespace(processor=processor)
        )
        assert result["input_ids"].tolist() == [[ord(processor.prefix)]]


def test_starvla_oft_keeps_the_host_builder_fallback_for_tensor_views(
    starvla_preprocessing,
):
    class Interface:
        def build_qwenvl_inputs(self, *, images, instructions):
            return {
                "pixel_values": torch.from_numpy(np.asarray(images[0][0]).copy()),
                "prompt": instructions,
            }

    image = torch.full((4, 5, 3), 127, dtype=torch.uint8)
    result = starvla_preprocessing.oft._build_oft_vlm_inputs(
        SimpleNamespace(qwen_vl_interface=Interface(), action_token="x"),
        num_action_chunks=2,
        examples=[{"image": [image], "lang": "pick"}],
    )
    torch.testing.assert_close(result["pixel_values"], image)
    assert "next 2 robot actions" in result["prompt"][0]


@pytest.mark.parametrize(("source", "bound"), [("q01q99", 0.5), ("minmax", 1.0)])
def test_starvla_action_stats_follow_the_configured_source(source, bound):
    action_space = _load_starvla_util("action_space")
    model = SimpleNamespace(norm_stats={"franka": {"action": _FRANKA_ACTION_STATS}})

    stats = action_space.resolve_action_norm_stats(
        model, "franka", action_dim=7, action_stats_source=source
    )

    np.testing.assert_array_equal(stats["q99"], [bound] * 7)
    np.testing.assert_array_equal(stats["q01"], [-bound] * 7)
    np.testing.assert_array_equal(stats["mask"], [True] * 6 + [False])


def test_starvla_action_stats_name_the_available_keys_for_an_unknown_key():
    action_space = _load_starvla_util("action_space")
    model = SimpleNamespace(norm_stats={"franka": {"action": _FRANKA_ACTION_STATS}})

    with pytest.raises(RuntimeError, match=r"available keys: \['franka'\]"):
        action_space.resolve_action_norm_stats(model, "libero_spatial", action_dim=7)


def test_starvla_action_stats_require_a_norm_stats_mapping():
    action_space = _load_starvla_util("action_space")

    with pytest.raises(RuntimeError, match="no usable 'norm_stats' mapping"):
        action_space.resolve_action_norm_stats(
            SimpleNamespace(norm_stats=None), "franka", action_dim=7
        )


def test_starvla_env_actions_keep_their_shape_and_map_the_libero_gripper(monkeypatch):
    action_space = _load_starvla_util("action_space")
    received_shapes = []

    def unnormalize_actions(actions, action_norm_stats):
        received_shapes.append(actions.shape)
        return actions

    tools = ModuleType("starVLA.model.tools")
    tools.FrameworkTools = SimpleNamespace(unnormalize_actions=unnormalize_actions)
    monkeypatch.setitem(sys.modules, "starVLA.model.tools", tools)

    normalized = np.zeros((2, 3, 7), dtype=np.float32)
    normalized[..., 0] = 0.25
    normalized[0, :, 6] = 1.0
    stats = {"q99": np.ones(7), "q01": -np.ones(7), "mask": np.ones(7, dtype=bool)}

    env_actions = action_space.unnormalize_actions_for_env(
        normalized, stats, policy_setup="libero"
    )

    # starVLA unnormalizes [T, action_dim]; the chunk layout comes back intact.
    assert received_shapes == [(6, 7)]
    assert env_actions.shape == (2, 3, 7)
    np.testing.assert_array_equal(env_actions[..., 0], 0.25)
    # LIBERO wants the 0/1 gripper as -1 (open) / +1 (closed).
    np.testing.assert_array_equal(env_actions[0, :, 6], -1.0)
    np.testing.assert_array_equal(env_actions[1, :, 6], 1.0)


def test_starvla_autocast_targets_the_worker_accelerator(monkeypatch):
    accelerator = _load_starvla_util("accelerator")
    # CPU stands in for a non-CUDA accelerator such as an Ascend NPU.
    monkeypatch.setattr(Worker, "torch_device_type", "cpu")

    with accelerator.accelerator_autocast(torch.bfloat16):
        # Use the CPU-specific queries because torch_musa's patch on
        # torch.is_autocast_enabled ignores the "cpu" device argument.
        assert torch.is_autocast_cpu_enabled()
        assert torch.get_autocast_cpu_dtype() == torch.bfloat16


def test_starvla_autocast_is_a_noop_without_an_accelerator(monkeypatch):
    accelerator = _load_starvla_util("accelerator")
    monkeypatch.setattr(Worker, "torch_device_type", None)

    with accelerator.accelerator_autocast(torch.bfloat16):
        assert not torch.is_autocast_cpu_enabled()
        assert not torch.is_autocast_enabled("cuda")


def test_starvla_gaussian_is_float32_and_keeps_the_gradient_path():
    accelerator = _load_starvla_util("accelerator")
    mean = torch.zeros(2, 3, dtype=torch.bfloat16, requires_grad=True)
    log_std = torch.nn.Parameter(torch.zeros(3))

    dist = accelerator.build_gaussian(mean, log_std.exp())
    sample = dist.rsample()

    assert dist.loc.dtype == dist.scale.dtype == sample.dtype == torch.float32
    dist.log_prob(sample.detach()).sum().backward()
    assert mean.grad is not None and mean.grad.dtype == torch.bfloat16
    assert log_std.grad is not None


class _QwenVisionPatchEmbed(torch.nn.Module):
    """Shape contract of Qwen2.5-VL PatchEmbed: Conv3d kernel == stride."""

    def __init__(self, in_channels=3, temporal=2, patch=4, embed_dim=8):
        super().__init__()
        self.in_channels = in_channels
        self.temporal_patch_size = temporal
        self.patch_size = patch
        kernel = (temporal, patch, patch)
        self.proj = torch.nn.Conv3d(
            in_channels, embed_dim, kernel_size=kernel, stride=kernel, bias=False
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = hidden_states.view(
            -1,
            self.in_channels,
            self.temporal_patch_size,
            self.patch_size,
            self.patch_size,
        )
        hidden_states = self.proj(hidden_states.to(self.proj.weight.dtype))
        return hidden_states.view(-1, self.proj.out_channels)


def test_qwen_vl_linear_patch_embed_matches_conv3d_and_backprops():
    from rlinf.models.embodiment.qwen_vl.linear_patch_embed import (
        _linear_patch_embed_forward,
    )

    torch.manual_seed(0)
    module = _QwenVisionPatchEmbed()
    patches = torch.randn(5, 3 * 2 * 4 * 4, requires_grad=True)

    conv_out = module(patches)
    linear_out = _linear_patch_embed_forward(module, patches)
    torch.testing.assert_close(linear_out, conv_out, rtol=1e-5, atol=1e-5)

    linear_out.sum().backward()
    assert module.proj.weight.grad is not None
    assert patches.grad is not None


def test_qwen_vl_linear_patch_embed_is_rebound_on_npu(monkeypatch):
    from rlinf.models.embodiment.qwen_vl.linear_patch_embed import (
        _linear_patch_embed_forward,
        patch_vision_patch_embed,
    )
    from rlinf.scheduler import AcceleratorType

    monkeypatch.setattr(Worker, "accelerator_type", AcceleratorType.NPU)
    model = torch.nn.Sequential(_QwenVisionPatchEmbed())
    original_forward = model[0].forward

    assert patch_vision_patch_embed(model) == 1
    assert model[0].forward.__func__ is _linear_patch_embed_forward
    assert original_forward.__func__ is not _linear_patch_embed_forward


def test_qwen_vl_linear_patch_embed_is_left_alone_on_nvidia(monkeypatch):
    from rlinf.models.embodiment.qwen_vl.linear_patch_embed import (
        patch_vision_patch_embed,
    )
    from rlinf.scheduler import AcceleratorType

    monkeypatch.setattr(Worker, "accelerator_type", AcceleratorType.NV_GPU)
    model = torch.nn.Sequential(_QwenVisionPatchEmbed())

    assert patch_vision_patch_embed(model) == 0
    assert model[0].forward.__func__ is _QwenVisionPatchEmbed.forward


_WAN_NPU_PATCHES = "rlinf.envs.sim.world_model.backend.npu_patches"


@pytest.fixture
def wan_dit(monkeypatch):
    """diffsynth's Wan DiT module, whose operators the NPU patches rebind."""
    from rlinf.utils.patcher import Patcher

    def flash_attention(q, k, v, num_heads, compatibility_mode=False):
        return q

    def rope_apply(x, freqs, num_heads):
        return x

    class RMSNorm(torch.nn.Module):
        def forward(self, x):
            return x

    dit = ModuleType("diffsynth.models.wan_video_dit")
    dit.flash_attention, dit.rope_apply, dit.RMSNorm = (
        flash_attention,
        rope_apply,
        RMSNorm,
    )
    for name in ("diffsynth", "diffsynth.models"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setitem(sys.modules, dit.__name__, dit)
    yield dit
    Patcher.clear()


def _import_wan_npu_patches(monkeypatch, *, mindiesd: bool) -> ModuleType:
    """Import the Wan NPU patches on an Ascend stack with or without MindIE-SD."""
    vendor = {"torch_npu": ModuleType("torch_npu"), "mindiesd": None}
    if mindiesd:
        names = (
            "mindiesd",
            "mindiesd.layers",
            "mindiesd.layers.flash_attn",
            "mindiesd.layers.flash_attn.attention_forward",
        )
        vendor.update({name: ModuleType(name) for name in names})
        vendor["mindiesd"].rotary_position_embedding = lambda *args, **kwargs: None
        vendor[names[-1]].attention_forward = lambda *args, **kwargs: None
    for name, module in vendor.items():
        monkeypatch.setitem(sys.modules, name, module)

    spec = importlib.util.find_spec(_WAN_NPU_PATCHES)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, _WAN_NPU_PATCHES, module)
    spec.loader.exec_module(module)
    return module


def _patch_like_wan_backend(npu_patches: ModuleType) -> None:
    """Run the patch sequence ``WanBackend._build_pipeline`` runs."""
    from rlinf.utils.patcher import Patcher

    Patcher.clear()
    npu_patches.apply_npu_patches(Patcher)
    Patcher.apply()


def _wan_operators(dit: ModuleType) -> tuple:
    return dit.flash_attention, dit.rope_apply, dit.RMSNorm.forward


def test_wan_npu_patches_leave_diffsynth_alone_on_nvidia(wan_dit, monkeypatch):
    from rlinf.scheduler import AcceleratorType

    npu_patches = _import_wan_npu_patches(monkeypatch, mindiesd=True)
    monkeypatch.setattr(Worker, "accelerator_type", AcceleratorType.NV_GPU)
    operators = _wan_operators(wan_dit)

    _patch_like_wan_backend(npu_patches)
    assert _wan_operators(wan_dit) == operators


def test_wan_npu_patches_log_why_mindiesd_is_unavailable(wan_dit, monkeypatch, caplog):
    from rlinf.scheduler import AcceleratorType

    npu_patches = _import_wan_npu_patches(monkeypatch, mindiesd=False)
    monkeypatch.setattr(Worker, "accelerator_type", AcceleratorType.NPU)
    operators = _wan_operators(wan_dit)

    _patch_like_wan_backend(npu_patches)
    assert _wan_operators(wan_dit) == operators
    assert "import of mindiesd halted" in caplog.text


def test_wan_npu_patches_rebind_the_dit_operators_on_every_build(wan_dit, monkeypatch):
    from rlinf.scheduler import AcceleratorType

    npu_patches = _import_wan_npu_patches(monkeypatch, mindiesd=True)
    monkeypatch.setattr(Worker, "accelerator_type", AcceleratorType.NPU)
    kernels = (
        npu_patches.npu_flash_attention,
        npu_patches.npu_rope_apply,
        npu_patches.npu_rmsnorm_forward,
    )

    # Every WanBackend in the process repeats the sequence on the patched module.
    for _ in range(2):
        _patch_like_wan_backend(npu_patches)
        assert _wan_operators(wan_dit) == kernels


_DREAMZERO_NPU_PATCHES = "rlinf.models.embodiment.dreamzero.patch.npu_patches"


@pytest.fixture
def dreamzero_npu_patches(monkeypatch) -> ModuleType:
    """DreamZero's NPU operators, loaded without the DreamZero (groot) package.

    The dreamzero package ``__init__`` builds the model and imports groot; the
    replacement operators only need torch.
    """
    path = (
        Path(__file__).resolve().parents[2]
        / "rlinf/models/embodiment/dreamzero/patch/npu_patches.py"
    )
    spec = importlib.util.spec_from_file_location(_DREAMZERO_NPU_PATCHES, path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, _DREAMZERO_NPU_PATCHES, module)
    spec.loader.exec_module(module)
    return module


def _complex_rope_params(max_seq_len: int, dim: int) -> torch.Tensor:
    """DreamZero's CUDA RoPE table: complex128 rotations per channel pair."""
    angles = torch.outer(
        torch.arange(max_seq_len),
        1.0 / torch.pow(10000, torch.arange(0, dim, 2).to(torch.float64).div(dim)),
    )
    return torch.polar(torch.ones_like(angles), angles)


def _complex_rope_apply(x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    batch, seq_len, heads, _ = x.shape
    pairs = torch.view_as_complex(x.double().reshape(batch, seq_len, heads, -1, 2))
    return torch.view_as_real(pairs * freqs.unsqueeze(0)).flatten(3).float()


def _video_rope_freqs(tables: list[torch.Tensor], f: int, h: int, w: int):
    """Concatenate the frame/height/width tables per token, as the DiT does."""
    return torch.cat(
        [
            tables[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
            tables[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            tables[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
        ],
        dim=-1,
    ).reshape(f * h * w, 1, -1)


def test_dreamzero_npu_rope_matches_the_complex_cuda_rope(dreamzero_npu_patches):
    ops = dreamzero_npu_patches
    head_dim, f, h, w = 128, 3, 4, 5
    num_action, num_state, blocks = 16, 1, 2
    splits = [head_dim - 4 * (head_dim // 6), 2 * (head_dim // 6), 2 * (head_dim // 6)]
    video = _video_rope_freqs([ops.rope_params(1024, d) for d in splits], f, h, w)
    video_ref = _video_rope_freqs(
        [_complex_rope_params(1024, d) for d in splits], f, h, w
    )
    action, action_ref = (
        ops.rope_params(10240, head_dim),
        _complex_rope_params(10240, head_dim),
    )
    state, state_ref = (
        ops.rope_params(1024, head_dim),
        _complex_rope_params(1024, head_dim),
    )
    torch.manual_seed(0)

    x = torch.randn(2, f * h * w, 4, head_dim)
    torch.testing.assert_close(
        ops.rope_apply(x, None, video), _complex_rope_apply(x, video_ref)
    )

    # Training appends every action block, then every state block.
    register = blocks * (num_action + num_state)
    x = torch.randn(2, f * h * w + register, 4, head_dim)
    expected = torch.cat(
        [
            video_ref,
            action_ref[: blocks * num_action].unsqueeze(1),
            state_ref[: blocks * num_state].unsqueeze(1),
        ]
    )
    torch.testing.assert_close(
        ops.rope_action_apply(x, video, action, state, register, num_action, num_state),
        _complex_rope_apply(x, expected),
    )

    # A cached rollout block uses the offsets of its own action/state index.
    x = torch.randn(2, f * h * w + num_action + num_state, 4, head_dim)
    expected = torch.cat(
        [
            video_ref,
            action_ref[num_action : 2 * num_action].unsqueeze(1),
            state_ref[num_state : 2 * num_state].unsqueeze(1),
        ]
    )
    torch.testing.assert_close(
        ops.causal_rope_action_apply(
            x, video, action, state, num_action + num_state, num_action, num_state, 1
        ),
        _complex_rope_apply(x, expected),
    )

    # FP32 angles drift ~3e-5 from FP64 at t=999; the DiT casts the embedding
    # to bf16 right after, whose rounding is ~100x coarser.
    timesteps = torch.tensor([0.0, 17.0, 999.0])
    angles = torch.outer(
        timesteps.double(),
        torch.pow(10000, -torch.arange(128, dtype=torch.float64).div(128)),
    )
    torch.testing.assert_close(
        ops.sinusoidal_embedding_1d(256, timesteps),
        torch.cat([angles.cos(), angles.sin()], dim=1).float(),
        atol=1e-4,
        rtol=0,
    )


def _masked_attention(q, k, v, mask):
    """Attention over [B, L, H, D] tensors with an explicit [B, Lq, Lk] mask."""
    q, k, v = q.float(), k.float(), v.float()
    scores = torch.einsum("bqhd,bkhd->bhqk", q, k) / q.shape[-1] ** 0.5
    scores = scores.masked_fill(~mask[:, None], float("-inf"))
    return torch.einsum("bhqk,bkhd->bqhd", scores.softmax(-1), v).nan_to_num(0.0)


def test_dreamzero_npu_attention_aligns_masks_like_flash_attention(
    dreamzero_npu_patches,
):
    attention = dreamzero_npu_patches.flash_attention
    torch.manual_seed(0)
    q = torch.randn(2, 6, 2, 8, dtype=torch.bfloat16)
    k = torch.randn(2, 10, 2, 8, dtype=torch.bfloat16)
    v = torch.randn(2, 10, 2, 8, dtype=torch.bfloat16)
    rows, cols = torch.arange(6)[:, None], torch.arange(10)[None]
    # FlashAttention aligns causal and window masks to the bottom-right corner,
    # so query i of 6 sees key i + 4 of 10, not key i as in SDPA's is_causal.
    diagonal = rows + 4
    lengths = torch.tensor([10, 7])
    cases = {
        "causal": ({"causal": True}, cols <= diagonal),
        "window": (
            {"window_size": (3, 0)},
            (cols >= diagonal - 3) & (cols <= diagonal),
        ),
        "k_lens": ({"k_lens": lengths}, cols < lengths[:, None, None]),
    }
    for name, (kwargs, mask) in cases.items():
        expected = _masked_attention(q, k, v, mask.expand(2, 6, 10))
        actual = attention(q, k, v, **kwargs)
        assert actual.dtype == torch.bfloat16, name
        torch.testing.assert_close(actual.float(), expected, atol=2e-2, rtol=2e-2)

    # Padded query rows have no keys to attend to and come back as zeros.
    q_lens = torch.tensor([6, 4])
    actual = attention(q, k, v, q_lens=q_lens, k_lens=lengths)
    assert actual[1, 4:].abs().max() == 0
    torch.testing.assert_close(
        actual[1, :4].float(),
        _masked_attention(q, k, v, (cols < 7).expand(2, 6, 10))[1, :4],
        atol=2e-2,
        rtol=2e-2,
    )


def test_dreamzero_npu_patches_leave_torch_alone_off_npu(
    dreamzero_npu_patches, monkeypatch
):
    from rlinf.scheduler import AcceleratorType
    from rlinf.utils.patcher import Patcher

    monkeypatch.setattr(Worker, "accelerator_type", AcceleratorType.NV_GPU)
    Patcher.clear()
    dreamzero_npu_patches.apply_npu_patches(Patcher)
    # Nothing is registered, so applying never imports DreamZero.
    Patcher.apply()
    Patcher.clear()

    assert not torch._dynamo.config.disable
    assert "torch_npu.contrib.transfer_to_npu" not in sys.modules


def _history_cfg():
    return OmegaConf.create(
        {
            "model": {
                "history_buffers": {
                    "main": {
                        "history_size": 2,
                        "min_history_size": 1,
                        "input_interval": 3,
                        "history_keys": ["main_images"],
                        "input_on_done": True,
                    }
                }
            }
        }
    )


def _append_step(manager: HistoryManager, value: int) -> None:
    manager.append_to_history_entries(
        {"main_images": torch.tensor([[value], [value + 10]])}
    )


def test_build_history_input_skips_between_interval_ticks():
    manager = HistoryManager(_history_cfg(), num_envs=2)
    _append_step(manager, 1)
    _append_step(manager, 2)

    history_input, history_length = manager.build_history_input(
        torch.tensor([False, False])
    )

    assert history_input == {}
    assert history_length == {}
    assert manager.history_counts == [2, 2]


def test_build_history_input_emits_on_interval_tick():
    manager = HistoryManager(_history_cfg(), num_envs=2)
    _append_step(manager, 1)
    _append_step(manager, 2)
    _append_step(manager, 3)

    history_input, history_length = manager.build_history_input(
        torch.tensor([False, False])
    )

    assert history_length == {"main": [2, 2]}
    assert history_input["main"]["main_images"][0] == [
        torch.tensor([2]),
        torch.tensor([3]),
    ]
    assert history_input["main"]["main_images"][1] == [
        torch.tensor([12]),
        torch.tensor([13]),
    ]


def _success_potential_state_machine():
    from rlinf.models.embodiment.reward.vlm_reward_model import (
        ShapedVLMRewardModel,
    )

    model = ShapedVLMRewardModel.__new__(ShapedVLMRewardModel)
    model.potential_gamma = 1.0
    model.potential_scale = 1.0
    model.potential_ema_alpha = 0.5
    model.potential_clip = 0.0
    model.success_threshold = 0.5
    model.success_bonus = 1.0
    model.success_confirmation_windows = 1
    model.gt_success_bonus = 0.0
    model.infer_micro_batch_size = 0
    model._previous_potentials = None
    model._success_fired = None
    model._success_streak = None
    return model


def test_empty_history_input_still_resets_shaping_state_on_done():
    model = _success_potential_state_machine()
    model._previous_potentials = torch.tensor([0.4, 0.8])
    model._success_fired = torch.tensor([True, True])
    model._success_streak = torch.tensor([3, 1], dtype=torch.int32)

    rewards = model.compute_reward(
        {
            "history_input": {},
            "dones": torch.tensor([True, False]),
        }
    )

    assert rewards.tolist() == pytest.approx([0.0, 0.0])
    assert torch.isnan(model._previous_potentials[0])
    assert float(model._previous_potentials[1]) == pytest.approx(0.8)
    assert model._success_fired.tolist() == [False, True]
    assert model._success_streak.tolist() == [0, 1]


def test_robotwin_t5_reward_scores_env_observations():
    from rlinf.models.embodiment.reward import get_reward_model_class

    model_cls = get_reward_model_class("robotwin_t5")
    model = model_cls.__new__(model_cls)
    torch.nn.Module.__init__(model)
    model.batch_size = 2
    model.register_buffer("_mean", torch.zeros(1, 3, 1, 1), False)
    seen = []

    def fake_logits(images, instructions):
        seen.append((images, instructions))
        return torch.zeros(images.shape[0])

    model._logits = fake_logits
    images = torch.tensor([0, 255, 51], dtype=torch.uint8).view(3, 1, 1, 1)

    rewards = model.compute_reward(
        {
            "main_images": images.expand(3, 4, 4, 3),
            "task_descriptions": ["a", "b", "c"],
        }
    )

    assert rewards.tolist() == pytest.approx([0.5, 0.5, 0.5])
    assert [batch.shape for batch, _ in seen] == [(2, 3, 4, 4), (1, 3, 4, 4)]
    frames = torch.cat([batch for batch, _ in seen])
    assert frames.amax(dim=(1, 2, 3)).tolist() == pytest.approx([0.0, 1.0, 0.2])
    assert [texts for _, texts in seen] == [["a", "b"], ["c"]]


@pytest.mark.parametrize("chunked", [False, True])
def test_gt_success_bonus_uses_only_valid_terminal_infos(chunked):
    from rlinf.models.embodiment.reward.vlm_reward_utils.common import (
        apply_gt_success_bonus,
    )

    rewards = torch.arange(5, dtype=torch.float32).reshape(-1, 1)
    dones = torch.tensor([True, True, False, True, False])
    if chunked:
        dones = torch.stack([dones, torch.zeros_like(dones)], dim=-1)
    reward_input = {
        "dones": dones,
        "env_infos": {
            "success": torch.tensor([False, True, True, True, False]),
            "_final_info": torch.tensor([True, True, False, False, True]),
            "final_info": {"success": torch.tensor([True, False, False, False, True])},
        },
    }

    result = apply_gt_success_bonus(rewards, reward_input, gt_success_bonus=20.0)

    torch.testing.assert_close(
        result, torch.tensor([[20.0], [1.0], [22.0], [23.0], [4.0]])
    )


@pytest.fixture
def video_processor_inputs():
    return {
        "input_ids": torch.tensor([[7, 11, 13, 17]]),
        "attention_mask": torch.ones(1, 4, dtype=torch.long),
        "pixel_values_videos": torch.arange(24, dtype=torch.float32).reshape(4, 6).T
        / 7,
        "video_grid_thw": torch.tensor([[1, 1, 2], [1, 2, 2]], dtype=torch.int32),
        "second_per_grid_ts": torch.tensor([0.25, 0.5], dtype=torch.float64),
        "mm_token_type_ids": torch.tensor([[0, 2, 2, 0]]),
    }


def test_video_transport_preserves_processor_outputs(video_processor_inputs):
    from rlinf.models.embodiment.reward.vlm_reward_utils.video_transport import (
        decode_video_inputs,
        encode_video_inputs,
    )

    restored = decode_video_inputs(encode_video_inputs(video_processor_inputs))

    assert restored.keys() == video_processor_inputs.keys()
    for key, original in video_processor_inputs.items():
        torch.testing.assert_close(restored[key], original, rtol=0, atol=0)


@pytest.mark.parametrize(
    "field, value, error",
    [
        ("attention_mask", [[1, 1, 1, 0]], "unpadded sample"),
        ("video_grid_thw", [[1, 1, 1]], "pixels do not match"),
        ("second_per_grid_ts", np.array([None], dtype=object), "allow_pickle=False"),
    ],
)
def test_video_transport_rejects_invalid_inputs(
    video_processor_inputs, field, value, error
):
    from rlinf.models.embodiment.reward.vlm_reward_utils.video_transport import (
        decode_video_inputs,
        encode_video_inputs,
    )

    video_processor_inputs[field] = value
    with pytest.raises(ValueError, match=error):
        decode_video_inputs(encode_video_inputs(video_processor_inputs))


VALUE_CLIP = 0.2
HUBER_DELTA = 10.0


def _critic_metrics(values, prev_values, returns, loss_mask=None):
    _, metrics = compute_ppo_critic_loss(
        values=values,
        returns=returns,
        prev_values=prev_values,
        value_clip=VALUE_CLIP,
        huber_delta=HUBER_DELTA,
        loss_mask=loss_mask,
    )
    return metrics


def test_value_clip_ratio_is_zero_when_no_update_is_clipped():
    prev_values = torch.zeros(4, 8)
    values = torch.full((4, 8), VALUE_CLIP / 2)
    returns = torch.zeros(4, 8)

    metrics = _critic_metrics(values, prev_values, returns)

    assert float(metrics["critic/value_clip_ratio"]) == pytest.approx(0.0)


def test_value_clip_ratio_reports_the_fraction_of_clipped_updates():
    prev_values = torch.zeros(4, 8)
    returns = torch.zeros(4, 8)
    # Half of the entries move outside the trust region, half stay inside.
    values = torch.full((4, 8), VALUE_CLIP / 2)
    values[:, :4] = 10 * VALUE_CLIP

    metrics = _critic_metrics(values, prev_values, returns)

    assert float(metrics["critic/value_clip_ratio"]) == pytest.approx(0.5)


def test_value_clip_ratio_grows_with_the_size_of_the_value_update():
    prev_values = torch.zeros(4, 8)
    returns = torch.zeros(4, 8)

    ratios = [
        float(
            _critic_metrics(torch.full((4, 8), scale), prev_values, returns)[
                "critic/value_clip_ratio"
            ]
        )
        for scale in (0.5 * VALUE_CLIP, 2 * VALUE_CLIP)
    ]

    assert ratios == [pytest.approx(0.0), pytest.approx(1.0)]


def test_value_clip_ratio_ignores_masked_out_entries():
    prev_values = torch.zeros(4, 8)
    returns = torch.zeros(4, 8)
    loss_mask = torch.zeros(4, 8, dtype=torch.bool)
    loss_mask[:, :2] = True

    # Every valid entry is clipped; every padded entry is not.
    values = torch.zeros(4, 8)
    values[:, :2] = 10 * VALUE_CLIP

    metrics = _critic_metrics(values, prev_values, returns, loss_mask=loss_mask)

    assert float(metrics["critic/value_clip_ratio"]) == pytest.approx(1.0)


def test_value_clip_ratio_broadcasts_a_narrower_loss_mask():
    prev_values = torch.zeros(4, 8, 3)
    returns = torch.zeros(4, 8, 3)
    loss_mask = torch.zeros(4, 8, 1, dtype=torch.bool)
    loss_mask[:, :4] = True

    values = torch.zeros(4, 8, 3)
    values[:, :2] = 10 * VALUE_CLIP

    metrics = _critic_metrics(values, prev_values, returns, loss_mask=loss_mask)

    # 2 of the 4 unmasked steps are clipped.
    assert float(metrics["critic/value_clip_ratio"]) == pytest.approx(0.5)


def test_value_clip_ratio_is_zero_when_every_entry_is_masked_out():
    prev_values = torch.zeros(4, 8)
    returns = torch.zeros(4, 8)
    loss_mask = torch.zeros(4, 8, dtype=torch.bool)
    values = torch.full((4, 8), 10 * VALUE_CLIP)

    metrics = _critic_metrics(values, prev_values, returns, loss_mask=loss_mask)

    assert float(metrics["critic/value_clip_ratio"]) == pytest.approx(0.0)


def test_value_loss_is_unchanged_by_the_metric_computation():
    torch.manual_seed(0)
    prev_values = torch.randn(4, 8)
    values = torch.randn(4, 8, requires_grad=True)
    returns = torch.randn(4, 8)

    loss, metrics = compute_ppo_critic_loss(
        values=values,
        returns=returns,
        prev_values=prev_values,
        value_clip=VALUE_CLIP,
        huber_delta=HUBER_DELTA,
        loss_mask=None,
    )

    value_pred_clipped = prev_values + (values - prev_values).clamp(
        -VALUE_CLIP, VALUE_CLIP
    )
    expected = torch.max(
        torch.nn.functional.huber_loss(
            values, returns, delta=HUBER_DELTA, reduction="none"
        ),
        torch.nn.functional.huber_loss(
            value_pred_clipped, returns, delta=HUBER_DELTA, reduction="none"
        ),
    ).mean()

    assert float(loss.detach()) == pytest.approx(float(expected.detach()), abs=1e-6)
    assert loss.requires_grad
    assert not metrics["critic/value_clip_ratio"].requires_grad


def test_create_builds_expected_sampler_types():
    constant = DelaySampler.create(
        OmegaConf.create({"type": "constant", "delay": 0.12})
    )
    uniform = DelaySampler.create(
        OmegaConf.create({"type": "uniform", "min_delay": 0.03, "max_delay": 0.08})
    )
    exponential = DelaySampler.create(
        OmegaConf.create({"type": "exponential", "rate": 0.5})
    )
    gaussian = DelaySampler.create(
        OmegaConf.create({"type": "gaussian", "mean": 0.20, "stddev": 0.03})
    )

    assert isinstance(constant, ConstantDelaySampler)
    assert isinstance(uniform, UniformDelaySampler)
    assert isinstance(exponential, ExponentialDelaySampler)
    assert isinstance(gaussian, GaussianDelaySampler)


def test_create_accepts_none():
    assert DelaySampler.create(None) is None


def test_same_seed_produces_same_sequence_per_sampler():
    first = UniformDelaySampler(min_delay=0.1, max_delay=0.2, seed=2026)
    second = UniformDelaySampler(min_delay=0.1, max_delay=0.2, seed=2026)

    assert first.sample(8) == second.sample(8)


def test_constant_sampler_uses_seconds_helpers():
    sampler = ConstantDelaySampler(delay=0.25)

    assert sampler.sample(3) == [0.25, 0.25, 0.25]
    assert sampler.sample_one() == 0.25


def test_gaussian_sampler_never_returns_negative_seconds():
    sampler = GaussianDelaySampler(mean=0, stddev=0.1, seed=0)

    assert all(delay >= 0 for delay in sampler.sample(100))


def test_invalid_ranges_raise_clear_errors():
    with pytest.raises(ValueError, match="min_delay must be <="):
        UniformDelaySampler(min_delay=0.2, max_delay=0.1)

    with pytest.raises(ValueError, match="rate must be > 0"):
        ExponentialDelaySampler(rate=0)


def test_num_samples_must_be_non_negative_int():
    sampler = ConstantDelaySampler(delay=1)

    with pytest.raises(TypeError, match="num_samples must be an int"):
        sampler.sample(1.5)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="num_samples must be >= 0"):
        sampler.sample(-1)


class _FakeEnv:
    """Minimal non-gym env exposing the chunk_step/reset surface."""

    def chunk_step(self, *args, **kwargs):
        return "stepped"

    def reset(self, *args, **kwargs):
        return "obs", {}


# Mock gymnasium and its transitive imports for unit-test environments that
# do not install the embodied extras. A minimal gym.Wrapper shim is enough
# because InsertDelay only delegates to self.env.


class _FakeGymEnv:
    pass


class _FakeGymWrapper:
    def __init__(self, env):
        self.env = env


_fake_gym = MagicMock()
_fake_gym.Env = _FakeGymEnv
_fake_gym.Wrapper = _FakeGymWrapper

if "gymnasium" not in sys.modules and importlib.util.find_spec("gymnasium") is None:
    sys.modules["gymnasium"] = _fake_gym
if "imageio" not in sys.modules and importlib.util.find_spec("imageio") is None:
    sys.modules["imageio"] = MagicMock()


def _delayed_env(delay: float):
    from rlinf.envs.wrappers import InsertDelay

    return InsertDelay(
        _FakeEnv(), OmegaConf.create({"type": "constant", "delay": delay})
    )


def test_chunk_step_does_not_block_the_caller():
    env = _delayed_env(0.5)

    start = time.monotonic()
    assert env.chunk_step() == "stepped"
    elapsed = time.monotonic() - start

    # The delay is sampled, not slept: blocking here would stall the event loop.
    assert elapsed < 0.05


def test_wait_delay_waits_out_the_accumulated_delay():
    env = _delayed_env(0.05)
    env.chunk_step()
    env.chunk_step()

    start = time.monotonic()
    asyncio.run(env.wait_delay())
    elapsed = time.monotonic() - start

    # Both sampled delays are paid, never dropped.
    assert elapsed == pytest.approx(0.1, abs=0.03)


def test_wait_delay_yields_to_other_coroutines():
    env = _delayed_env(0.2)
    env.chunk_step()
    progressed = []

    async def main():
        async def ticker():
            for _ in range(4):
                await asyncio.sleep(0.01)
                progressed.append(1)

        await asyncio.gather(env.wait_delay(), ticker())

    asyncio.run(main())
    # A blocking sleep would have starved the ticker entirely.
    assert len(progressed) == 4


def test_wait_delay_is_a_noop_when_nothing_is_pending():
    env = _delayed_env(0.5)

    start = time.monotonic()
    asyncio.run(env.wait_delay())

    assert time.monotonic() - start < 0.05


def test_delay_metrics_report_every_sample():
    env = _delayed_env(0.03)
    env.chunk_step()
    env.reset()

    metrics = env.insert_delay_metrics()

    assert metrics.tolist() == pytest.approx([0.03, 0.03])
    assert env.insert_delay_metrics().numel() == 0


class _FakeApxInfModel:
    action_horizon = 10
    action_dim = 32
    num_views = 2
    image_size = 224

    def __init__(self, output_shape=(10, 32)):
        self.output_shape = output_shape
        self.calls = []
        self.closed = False

    def infer_rgb(self, rgb_u8, layout, token_ids, *, noise=None):
        self.calls.append((rgb_u8, layout, token_ids, noise))
        offset = len(self.calls) * 1000
        return (
            np.arange(np.prod(self.output_shape), dtype=np.float32).reshape(
                self.output_shape
            )
            + offset
        )

    def close(self):
        self.closed = True


class _FakeApxInfProcessor:
    def __init__(self):
        self.preprocess_calls = []
        self.postprocess_calls = []

    def preprocess_batch(self, env_obs, *, num_views, image_size):
        self.preprocess_calls.append((env_obs, num_views, image_size))
        prepared = []
        for index in range(len(env_obs["task_descriptions"])):
            prepared.append(
                {
                    "rgb_u8": np.full(
                        (num_views, image_size, image_size, 3),
                        index,
                        dtype=np.uint8,
                    ),
                    "token_ids": np.array([index, index + 1], dtype=np.uint32),
                    "state": np.full(32, index, dtype=np.float32),
                }
            )
        return prepared

    def postprocess_batch(self, normalized_actions, prepared):
        self.postprocess_calls.append((normalized_actions.copy(), prepared))
        return torch.from_numpy(normalized_actions[:, :5, :7].copy())


def _apxinf_model_cfg(**apxinf_overrides):
    apxinf = {
        "action_horizon": 10,
        "num_flow_steps": 5,
        "noise_source": "apxinf",
        "seed": 0,
        **apxinf_overrides,
    }
    return OmegaConf.create(
        {
            "model_type": "openpi",
            "model_path": "/not/loaded/in/unit/test",
            "num_action_chunks": 5,
            "action_dim": 7,
            "openpi": {
                "config_name": "pi05_libero",
                "num_steps": 5,
                "noise_method": "flow_sde",
                "noise_level": 0.3,
            },
            "apxinf": apxinf,
        }
    )


def _apxinf_env_obs(batch_size=2):
    return {
        "main_images": torch.zeros(batch_size, 8, 8, 3, dtype=torch.uint8),
        "wrist_images": torch.ones(batch_size, 8, 8, 3, dtype=torch.uint8),
        "extra_view_images": None,
        "states": torch.zeros(batch_size, 8),
        "task_descriptions": [f"task {index}" for index in range(batch_size)],
    }


def _apxinf_adapter(*, model=None, processor=None, **apxinf_overrides):
    return OpenPIApxInfAdapter(
        _apxinf_model_cfg(**apxinf_overrides),
        "cpu",
        model=model or _FakeApxInfModel(),
        processor=processor or _FakeApxInfProcessor(),
    )


def test_apxinf_strips_openpi_prompt_padding_before_l1_inference():
    transformed = {
        "tokenized_prompt": np.array([2, 42, 108, 0, 0], dtype=np.int32),
        "tokenized_prompt_mask": np.array([True, True, True, False, False]),
    }

    tokens = _active_token_ids(transformed)

    np.testing.assert_array_equal(tokens, np.array([2, 42, 108], dtype=np.uint32))
    assert tokens.flags.c_contiguous


def test_apxinf_calls_l1_infer_rgb_and_delegates_pre_and_postprocessing():
    model = _FakeApxInfModel()
    processor = _FakeApxInfProcessor()
    adapter = _apxinf_adapter(model=model, processor=processor)
    env_obs = _apxinf_env_obs()

    actions, result = adapter.predict_action_batch(env_obs, mode="eval")

    assert actions.shape == (2, 5, 7)
    assert actions.dtype == torch.float32
    assert processor.preprocess_calls == [(env_obs, 2, 224)]
    assert len(model.calls) == 2
    assert model.calls[0][0].shape == (2, 224, 224, 3)
    assert model.calls[0][0].dtype == np.uint8
    assert model.calls[0][1] == "nhwc"
    assert model.calls[0][2].dtype == np.uint32
    assert model.calls[0][3] is None
    normalized = processor.postprocess_calls[0][0]
    assert normalized.shape == (2, 10, 32)
    assert len(result["apxinf_timing"]) == 2


def test_apxinf_explicit_noise_is_split_and_forwarded_exactly():
    model = _FakeApxInfModel()
    adapter = _apxinf_adapter(model=model, noise_source="observation")
    env_obs = _apxinf_env_obs()
    env_obs["noise"] = torch.arange(2 * 10 * 32, dtype=torch.float32).reshape(2, 10, 32)

    adapter.predict_action_batch(env_obs)

    np.testing.assert_array_equal(model.calls[0][3], env_obs["noise"][0].numpy())
    np.testing.assert_array_equal(model.calls[1][3], env_obs["noise"][1].numpy())


def test_apxinf_observation_noise_is_required():
    adapter = _apxinf_adapter(noise_source="observation")
    with pytest.raises(ValueError, match="requires env_obs"):
        adapter.predict_action_batch(_apxinf_env_obs())


def test_apxinf_observation_noise_does_not_override_other_noise_sources():
    env_obs = _apxinf_env_obs()
    explicit_noise = torch.full((2, 10, 32), 123.0)
    env_obs["noise"] = explicit_noise

    apxinf_model = _FakeApxInfModel()
    _apxinf_adapter(model=apxinf_model, noise_source="apxinf").predict_action_batch(
        env_obs
    )
    assert all(call[3] is None for call in apxinf_model.calls)

    torch_model = _FakeApxInfModel()
    torch_adapter = _apxinf_adapter(model=torch_model, noise_source="torch")
    torch_adapter.predict_action_batch(env_obs)
    assert all(call[3] is not None for call in torch_model.calls)
    for index, call in enumerate(torch_model.calls):
        assert not np.array_equal(call[3], explicit_noise[index].numpy())


def test_apxinf_torch_noise_is_reproducible_and_has_model_shape():
    model_a = _FakeApxInfModel()
    model_b = _FakeApxInfModel()
    adapter_a = _apxinf_adapter(model=model_a, noise_source="torch", seed=7)
    adapter_b = _apxinf_adapter(model=model_b, noise_source="torch", seed=7)

    adapter_a.predict_action_batch(_apxinf_env_obs())
    adapter_b.predict_action_batch(_apxinf_env_obs())

    assert model_a.calls[0][3].shape == (10, 32)
    np.testing.assert_array_equal(model_a.calls[0][3], model_b.calls[0][3])
    np.testing.assert_array_equal(model_a.calls[1][3], model_b.calls[1][3])


def test_apxinf_rejects_bad_normalized_action_shape():
    adapter = _apxinf_adapter(model=_FakeApxInfModel(output_shape=(10, 7)))
    with pytest.raises(ValueError, match="normalized actions have shape"):
        adapter.predict_action_batch(_apxinf_env_obs(batch_size=1))


def test_apxinf_rejects_mismatched_openpi_and_apxinf_flow_steps():
    with pytest.raises(ValueError, match="must match OpenPI num_steps"):
        _apxinf_adapter(num_flow_steps=10)


def test_apxinf_rejects_training_mode():
    adapter = _apxinf_adapter()
    with pytest.raises(ValueError, match="eval-only"):
        adapter.predict_action_batch(_apxinf_env_obs(), mode="train")


def test_apxinf_close_delegates_to_model():
    model = _FakeApxInfModel()
    adapter = _apxinf_adapter(model=model)
    adapter.close()
    assert model.closed


def test_so101_openpi_transforms_pad_six_joint_contract():
    np = pytest.importorskip("numpy")
    from rlinf.models.embodiment.openpi.modules import model as openpi_model
    from rlinf.models.embodiment.openpi.policies.so101_policy import SO101Inputs

    image = np.zeros((8, 8, 3), dtype=np.uint8)
    result = SO101Inputs(action_dim=32, model_type=openpi_model.ModelType.PI05)(
        {
            "observation/image": image,
            "observation/state": np.zeros(6, dtype=np.float32),
            "actions": np.zeros((20, 6), dtype=np.float32),
            "prompt": "reach a joint configuration",
        }
    )
    assert result["state"].shape == (32,)
    assert result["actions"].shape == (20, 32)
    assert result["image"]["base_0_rgb"].shape == image.shape
    assert not result["image_mask"]["left_wrist_0_rgb"]


def test_aloha_inputs_mask_wrist_views_missing_from_a_head_only_observation():
    np = pytest.importorskip("numpy")
    from rlinf.models.embodiment.openpi.policies.aloha_policy import AlohaInputs

    image = np.zeros((8, 8, 3), dtype=np.uint8)
    result = AlohaInputs(adapt_to_pi=False)(
        {
            "observation/image": image,
            "observation/wrist_image": None,
            "observation/state": np.zeros(14, dtype=np.float32),
            "prompt": "adjust the bottle",
        }
    )
    assert result["image_mask"]["base_0_rgb"]
    for view in ("left_wrist_0_rgb", "right_wrist_0_rgb"):
        assert not result["image_mask"][view]
        assert result["image"][view].shape == image.shape


def test_so101_dataconfig_repacks_lerobot_task_as_prompt(monkeypatch):
    np = pytest.importorskip("numpy")
    _stub_openpi_tokenizer(monkeypatch)
    from rlinf.models.embodiment.openpi.dataconfig.so101_dataconfig import (
        SO101JointDataConfig,
    )
    from rlinf.models.embodiment.openpi.pi0_config import Pi0Config

    data_config = SO101JointDataConfig(repo_id="so101_joint").create(
        assets_dirs=Path("/tmp/nonexistent-openpi-assets"),
        model_config=Pi0Config(pi05=True),
    )
    raw_sample = {
        "image": np.zeros((8, 8, 3), dtype=np.uint8),
        "state": np.zeros(6, dtype=np.float32),
        "actions": np.zeros((2, 6), dtype=np.float32),
        "task": "reach a joint configuration",
    }

    repacked = data_config.repack_transforms.inputs[0](raw_sample)

    assert repacked["prompt"] == raw_sample["task"]
    assert "task" not in repacked


def _stub_apxinf_robo(monkeypatch, resolved_tactics=None):
    """Install a fake ``apxinf_robo`` and record what ``_load_model`` asks it for."""
    seen = {}

    def load_bare_model(path, **kwargs):
        seen["path"] = path
        seen["kwargs"] = kwargs
        return _FakeApxInfModel()

    def resolve_tactics(device, precision, **kwargs):
        seen["resolve"] = {"device": device, "precision": precision, **kwargs}
        return resolved_tactics

    module = ModuleType("apxinf_robo")
    module.load_bare_model = load_bare_model
    engine = ModuleType("apxinf_robo.engine")
    engine.resolve_tactics = resolve_tactics
    module.engine = engine
    monkeypatch.setitem(sys.modules, "apxinf_robo", module)
    monkeypatch.setitem(sys.modules, "apxinf_robo.engine", engine)
    return seen


def test_apxinf_loads_through_the_apxinf_robo_l1_entry_point(monkeypatch):
    seen = _stub_apxinf_robo(monkeypatch)

    OpenPIApxInfAdapter(_apxinf_model_cfg(), "cpu", processor=_FakeApxInfProcessor())

    assert seen["path"] == Path("/not/loaded/in/unit/test")
    kwargs = seen["kwargs"]
    assert kwargs["model"] == "pi05"
    assert kwargs["device"] == "cpu"
    assert kwargs["precision"] == "bf16"
    assert kwargs["action_horizon"] == 10
    assert kwargs["num_flow_steps"] == 5
    assert kwargs["sampling_seed"] == 0
    # Left out so load_bare_model selects the tuned tactics.
    assert "tactics" not in kwargs
    assert "resolve" not in seen


def test_apxinf_a_configured_tactics_file_wins_over_the_default_selection(monkeypatch):
    seen = _stub_apxinf_robo(monkeypatch)

    OpenPIApxInfAdapter(
        _apxinf_model_cfg(tactics="/mine.json"), "cpu", processor=_FakeApxInfProcessor()
    )

    assert seen["kwargs"]["tactics"] == "/mine.json"
    assert "resolve" not in seen


def test_apxinf_an_explicit_weights_file_resolves_tactics_from_the_checkpoint_dir(
    monkeypatch,
):
    seen = _stub_apxinf_robo(monkeypatch, resolved_tactics="/ckpt/tactics.json")

    OpenPIApxInfAdapter(
        _apxinf_model_cfg(checkpoint="/ckpt/model-00001-of-00002.safetensors"),
        "cpu",
        processor=_FakeApxInfProcessor(),
    )

    # The weights file goes to the loader, the directory to the tactics lookup:
    # keying the lookup on the file would miss a checkpoint-local tactics.json.
    assert seen["path"] == Path("/ckpt/model-00001-of-00002.safetensors")
    assert seen["resolve"]["model_dir"] == Path("/not/loaded/in/unit/test")
    assert seen["resolve"]["precision"] == "bf16"
    assert seen["kwargs"]["tactics"] == "/ckpt/tactics.json"


def test_apxinf_a_missing_apxinf_robo_names_what_to_install(monkeypatch):
    # ``None`` in sys.modules is how CPython marks an import as unavailable.
    monkeypatch.setitem(sys.modules, "apxinf_robo", None)

    with pytest.raises(ImportError, match="apxinf_robo"):
        OpenPIApxInfAdapter(
            _apxinf_model_cfg(), "cpu", processor=_FakeApxInfProcessor()
        )


# PhyAI rollout backend. Workers are built through their constructor; only Ray
# placement, the weight-sync transport, and the PhyAI engine are faked.

_PHYAI_INSTALLED = importlib.util.find_spec("phyai") is not None
_requires_phyai = pytest.mark.skipif(
    not _PHYAI_INSTALLED, reason="PhyAI is not installed"
)


def _phyai_cfg(
    *,
    only_eval=False,
    openpi=None,
    phyai=None,
    algorithm=None,
    collect_transitions=False,
    rollout_model=None,
    ckpt_path=None,
):
    model = {
        "model_type": "openpi",
        "model_path": "/checkpoint",
        "precision": "bf16",
        "num_action_chunks": 5,
        "action_dim": 7,
        "num_steps": 3,
        "add_value_head": True,
        "openpi": {
            "config_name": "pi05_libero",
            "action_horizon": 10,
            "model_action_dim": 32,
            "max_token_len": 200,
            "num_images_in_input": 2,
            "value_after_vlm": True,
            **(openpi or {}),
        },
    }
    env = {"rollout_epoch": 1, "total_num_envs": 2, "max_steps_per_rollout_epoch": 10}
    cfg = {
        "runner": {
            "only_eval": only_eval,
            "val_check_interval": -1,
            "ckpt_path": ckpt_path,
        },
        "env": {"group_name": "EnvGroup", "train": env, "eval": dict(env)},
        "actor": {"group_name": "ActorGroup", "model": model},
        "rollout": {
            "group_name": "RolloutGroup",
            "pipeline_stage_num": 1,
            "collect_transitions": collect_transitions,
            "model": {**model, **(rollout_model or {})},
            "phyai": {"plugin": "pi05", **(phyai or {})},
        },
        "weight_syncer": {
            "type": "bucket",
            "bucket": {
                "bucket_size": 1 << 20,
                "bucket_dtype": None,
                "bucket_device": "cpu",
            },
        },
    }
    if algorithm is not None:
        cfg["algorithm"] = algorithm
    cfg = OmegaConf.create(cfg)
    # Hydra-composed configs are in struct mode, so missing keys raise.
    OmegaConf.set_struct(cfg, True)
    return cfg


class _OneGpuPlacement:
    def __init__(self, cfg, cluster):
        del cfg, cluster

    def get_world_size(self, component):
        del component
        return 1


def _build_phyai_worker(monkeypatch, cfg):
    """Build rank 0 of a one-GPU PhyAI rollout group without starting Ray."""

    def init_scheduler_side(worker):
        worker._rank = 0
        worker._world_size = 1
        worker._group_name = "RolloutGroup"
        worker.global_accelerator_ids = [0]
        worker._logger = logging.getLogger("phyai-test")
        worker._stacklevel = 1

    monkeypatch.setattr(Worker, "__init__", init_scheduler_side)
    monkeypatch.setattr(phyai_rollout_worker, "Cluster", lambda: None)
    monkeypatch.setattr(
        phyai_rollout_worker, "HybridComponentPlacement", _OneGpuPlacement
    )
    return PhyAIRolloutWorker(cfg)


class _FakePhyAIEngine:
    """Records what the worker asks of a PhyAI engine and returns ``result``."""

    def __init__(self, args=None):
        self.args = args
        self.kernel_env = os.environ.get("PHYAI_KERNEL_CONFIG")
        self.result = None
        self.requests = []
        self.events = []

    def step(self, request):
        self.requests.append(request)
        return self.result

    def rollout_step(self, request):
        self.requests.append(request)
        return self.result

    def begin_weight_update(self):
        self.events.append("begin")

    def update_weights(self, state_dict):
        self.events.append(("update", state_dict))

    def finish_weight_update(self, version=None):
        self.events.append(("finish", version))
        return SimpleNamespace(loaded=[])

    def abort_weight_update(self):
        self.events.append("abort")


def _phyai_input_transform(sample):
    base = np.asarray(sample["observation/image"], dtype=np.uint8)
    wrist = np.asarray(sample["observation/wrist_image"], dtype=np.uint8)
    state = np.asarray(sample["observation/state"], dtype=np.float64) / 10
    prompt_length = min(len(sample["prompt"]), 8)
    return {
        "image": {
            IMAGE_KEYS[0]: base,
            IMAGE_KEYS[1]: wrist,
            IMAGE_KEYS[2]: np.zeros_like(base),
        },
        "image_mask": {
            IMAGE_KEYS[0]: np.bool_(True),
            IMAGE_KEYS[1]: np.bool_(True),
            IMAGE_KEYS[2]: np.bool_(False),
        },
        "state": state,
        "tokenized_prompt": np.arange(8, dtype=np.int64),
        "tokenized_prompt_mask": np.arange(8) < prompt_length,
    }


def _phyai_output_transform(sample):
    return {"actions": sample["actions"][..., :7] + sample["state"][0]}


def _phyai_env_obs(batch_size=2):
    image_size = batch_size * 224 * 224 * 3
    main_images = torch.arange(image_size, dtype=torch.int64)
    wrist_images = torch.arange(image_size, dtype=torch.int64).flip(0)
    return {
        "main_images": main_images.remainder(251)
        .to(torch.uint8)
        .view(batch_size, 224, 224, 3),
        "wrist_images": wrist_images.remainder(251)
        .to(torch.uint8)
        .view(batch_size, 224, 224, 3),
        "states": torch.arange(batch_size * 8, dtype=torch.float32).view(batch_size, 8),
        "task_descriptions": ["pick", "place"][:batch_size],
    }


def _phyai_rollout_result(batch_size=2):
    return SimpleNamespace(
        actions=torch.arange(batch_size * 10 * 32, dtype=torch.float32).view(
            batch_size, 10, 32
        ),
        chains=torch.arange(batch_size * 4 * 10 * 32, dtype=torch.float32).view(
            batch_size, 4, 10, 32
        ),
        transition_logprobs=torch.arange(
            batch_size * 3 * 10 * 32, dtype=torch.float32
        ).view(batch_size, 3, 10, 32),
        raw_values=torch.tensor([[1.0], [2.0]]),
    )


def _init_phyai_worker(monkeypatch, cfg):
    """Build a PhyAI worker and run ``init_worker`` against a fake engine."""
    import phyai.engine
    import phyai.engine_config
    import phyai.models.pi05.main_pi05

    engines = []

    def make_engine(args):
        engines.append(_FakePhyAIEngine(args))
        return engines[-1]

    # Record the constructor arguments instead of validating them on a CPU host.
    for module, name in [
        (phyai.engine_config, "RuntimeConfig"),
        (phyai.engine_config, "DeviceConfig"),
        (phyai.engine_config, "EngineConfig"),
        (phyai.models.pi05.main_pi05, "PI05Args"),
        (phyai.engine, "EngineArgs"),
    ]:
        monkeypatch.setattr(module, name, SimpleNamespace)
    monkeypatch.setattr(phyai.engine, "Engine", make_engine)

    transform_calls = []

    def build_transforms(model_path, config_name, data_kwargs=None):
        transform_calls.append((model_path, config_name, data_kwargs))
        return [_phyai_input_transform], [_phyai_output_transform]

    # The real builder reads normalization stats from the checkpoint directory.
    monkeypatch.setattr(
        phyai_rollout_worker, "build_openpi_transforms", build_transforms
    )
    monkeypatch.setattr(Worker, "torch_device_type", "cpu")
    worker = _build_phyai_worker(monkeypatch, cfg)
    worker.init_worker()
    return worker, engines[0], transform_calls


def test_phyai_worker_rejects_an_unknown_engine_plugin(monkeypatch):
    with pytest.raises(NotImplementedError, match="pi05"):
        _build_phyai_worker(monkeypatch, _phyai_cfg(phyai={"plugin": "unknown"}))


def test_phyai_eval_worker_accepts_a_config_without_algorithm(monkeypatch):
    # Standalone evaluation configs have no algorithm section.
    worker = _build_phyai_worker(monkeypatch, _phyai_cfg(only_eval=True))

    assert worker.only_eval
    assert not worker.enable_prefix
    assert worker.weight_syncer is None


@pytest.mark.parametrize(
    ("collect_transitions", "loss_type", "expected"),
    [
        (False, "actor_critic", False),
        (True, "actor_critic", True),
        (True, "prefix_off_policy", False),
    ],
)
def test_phyai_worker_sends_raw_transition_obs_only_when_the_actor_reads_them(
    monkeypatch, collect_transitions, loss_type, expected
):
    cfg = _phyai_cfg(
        collect_transitions=collect_transitions,
        algorithm={"loss_type": loss_type},
    )
    worker = _build_phyai_worker(monkeypatch, cfg)

    assert worker.collect_raw_transition_obs is expected


def test_phyai_evaluate_routes_each_pipeline_stage_through_the_env_channel(
    monkeypatch,
):
    class _AsyncResult:
        def __init__(self, value):
            self.value = value

        async def async_wait(self):
            return self.value

    cfg = _phyai_cfg(only_eval=True)
    cfg.rollout.pipeline_stage_num = 2
    cfg.env.eval.total_num_envs = 4
    cfg.env.eval.max_steps_per_rollout_epoch = 5
    worker = _build_phyai_worker(monkeypatch, cfg)

    recv_calls = []
    send_calls = []
    predict_calls = []

    def recv_from(**kwargs):
        recv_calls.append(kwargs)
        stage_id = kwargs["route_key"]
        chunks = [
            {
                "obs": {
                    "states": torch.tensor([[stage_id * 2 + offset]]),
                    "task_descriptions": [f"stage-{stage_id}-{offset}"],
                },
                "final_obs": {"states": torch.tensor([[99]])},
                "rlt_switch_flags": torch.ones(1, dtype=torch.bool),
                "intervene_flags": torch.ones(1, dtype=torch.bool),
            }
            for offset in range(2)
        ]
        assert all(kwargs["infer_batch_size_fn"](chunk) == 1 for chunk in chunks)
        merged = kwargs["merge_fn"](chunks)
        assert set(merged) == {"obs"}
        return _AsyncResult(merged)

    def predict(obs, mode):
        predict_calls.append((obs, mode))
        return torch.zeros(2, 1, 1), {}

    # The channel transport and inference are out of scope here.
    monkeypatch.setattr(worker, "recv_from", recv_from)
    monkeypatch.setattr(worker, "send_to", lambda **kwargs: send_calls.append(kwargs))
    monkeypatch.setattr(worker, "predict", predict)

    asyncio.run(inspect.unwrap(PhyAIRolloutWorker.evaluate)(worker, "input", "output"))

    assert [call["route_key"] for call in recv_calls] == [0, 1]
    assert all(call["group_name"] == "EnvGroup" for call in recv_calls)
    assert all(call["channel"] == "input" for call in recv_calls)
    assert all(call["tag"] == "eval_rollout_results" for call in recv_calls)
    assert all(call["batch_size"] == 2 for call in recv_calls)
    assert len(predict_calls) == 2
    for stage_id, (obs, mode) in enumerate(predict_calls):
        assert mode == "eval"
        assert torch.equal(
            obs["states"], torch.tensor([[stage_id * 2], [stage_id * 2 + 1]])
        )
        assert obs["task_descriptions"] == [
            f"stage-{stage_id}-0",
            f"stage-{stage_id}-1",
        ]
    assert [call["route_key"] for call in send_calls] == [0, 1]
    assert all(call["group_name"] == "EnvGroup" for call in send_calls)
    assert all(call["channel"] == "output" for call in send_calls)
    assert all(call["tag"] == "eval_rollout_results" for call in send_calls)
    assert all(call["batch_size"] == 2 for call in send_calls)
    assert all(call["data"].device.type == "cpu" for call in send_calls)
    assert all(call["data"].is_contiguous() for call in send_calls)


def _phyai_worker_with_engine(monkeypatch):
    worker = _build_phyai_worker(monkeypatch, _phyai_cfg())
    engine = _FakePhyAIEngine()
    # Stands in for init_worker, which needs the PhyAI package.
    worker._engine = engine
    worker._weight_target = phyai_rollout_worker._PhyAIWeightTarget(engine)
    return worker, engine


def _broadcast_buckets(monkeypatch, worker, buckets):
    """Deliver ``buckets`` in order through the worker's weight broadcast."""

    class _Pending:
        def __init__(self, value):
            self.value = value

        async def async_wait(self):
            if isinstance(self.value, Exception):
                raise self.value
            return self.value

    pending = iter(buckets)
    monkeypatch.setattr(
        worker, "broadcast", lambda *args, **kwargs: _Pending(next(pending))
    )


def _bucket_header(total_buckets, policy_step, version):
    return {
        "total_buckets": torch.tensor(total_buckets),
        "syncer_policy_step": torch.tensor(policy_step),
        "syncer_version": torch.tensor(version),
    }


@pytest.mark.parametrize("has_accelerator", [False, True])
def test_phyai_weight_sync_loads_every_bucket_in_phyai_layout(
    monkeypatch, has_accelerator
):
    worker, engine = _phyai_worker_with_engine(monkeypatch)
    empty_cache = MagicMock()
    worker.torch_platform = (
        SimpleNamespace(empty_cache=empty_cache) if has_accelerator else None
    )
    qkv = torch.arange(18, dtype=torch.float32).reshape(6, 3)
    gating = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
    value_bias = torch.ones(4)
    _broadcast_buckets(
        monkeypatch,
        worker,
        [
            {
                **_bucket_header(total_buckets=2, policy_step=3, version=7),
                "model.img.encoder.layers.0.attn.in_proj_weight": qkv,
            },
            {
                "model.llm.layers.0.mlps.1.w_gating": gating,
                "value_head.mlp.0.bias": value_bias,
            },
        ],
    )

    asyncio.run(inspect.unwrap(PhyAIRolloutWorker.sync_model_from_actor)(worker))

    assert engine.events[0] == "begin"
    assert [event[0] for event in engine.events[1:3]] == ["update", "update"]
    assert engine.events[3] == ("finish", 7)
    assert worker.version == 7
    assert worker.policy_step == 3
    weights = {**engine.events[1][1], **engine.events[2][1]}
    vision_prefix = (
        "paligemma_with_expert.paligemma.model.vision_tower.vision_model."
        "encoder.layers.0.self_attn"
    )
    assert torch.equal(weights[f"{vision_prefix}.q_proj.weight"], qkv[:2])
    assert torch.equal(weights[f"{vision_prefix}.k_proj.weight"], qkv[2:4])
    assert torch.equal(weights[f"{vision_prefix}.v_proj.weight"], qkv[4:])
    expert_prefix = "paligemma_with_expert.gemma_expert.model.layers.0.mlp"
    assert torch.equal(weights[f"{expert_prefix}.gate_proj.weight"], gating[0].T)
    assert torch.equal(weights[f"{expert_prefix}.up_proj.weight"], gating[1].T)
    assert weights["value_head.mlp.0.bias"] is value_bias
    if has_accelerator:
        empty_cache.assert_called_once_with()
    else:
        empty_cache.assert_not_called()


def test_phyai_weight_sync_aborts_and_keeps_the_version_when_a_bucket_fails(
    monkeypatch,
):
    worker, engine = _phyai_worker_with_engine(monkeypatch)
    _broadcast_buckets(
        monkeypatch,
        worker,
        [
            {
                **_bucket_header(total_buckets=2, policy_step=3, version=7),
                "value_head.mlp.0.bias": torch.ones(4),
            },
            ConnectionError("actor rank 0 went away"),
        ],
    )

    with pytest.raises(ConnectionError, match="went away"):
        asyncio.run(inspect.unwrap(PhyAIRolloutWorker.sync_model_from_actor)(worker))

    assert [
        event if isinstance(event, str) else event[0] for event in engine.events
    ] == [
        "begin",
        "update",
        "abort",
    ]
    assert worker.version == 0
    assert worker.policy_step == 0


@_requires_phyai
@pytest.mark.parametrize("only_eval", [False, True])
@pytest.mark.parametrize(
    "kernel_config",
    [
        None,
        "~/phyai-kernel.yaml",
        {
            "schema": "phyai.kernel/v1",
            "profile": "static",
            "defaults": {"fallback": "error"},
            "overrides": [],
        },
    ],
)
def test_phyai_init_builds_the_engine_from_the_model_config(
    monkeypatch, tmp_path, only_eval, kernel_config
):
    monkeypatch.setenv("PHYAI_KERNEL_CONFIG", "/environment/kernel.yaml")
    trained_weight = torch.ones(4, 4)
    ckpt_path = tmp_path / "trained.pt"
    torch.save({"model.state_proj.weight": trained_weight}, ckpt_path)
    cfg = _phyai_cfg(
        only_eval=only_eval,
        ckpt_path=str(ckpt_path),
        phyai={"params_dtype": "bf16", "kernel_config": kernel_config},
        rollout_model={"model_path": "/rollout-checkpoint", "num_action_chunks": 10},
    )

    worker, engine, transform_calls = _init_phyai_worker(monkeypatch, cfg)

    # An inline kernel policy hides the environment override from the engine only.
    assert engine.kernel_env == (
        None if isinstance(kernel_config, dict) else "/environment/kernel.yaml"
    )
    assert os.environ["PHYAI_KERNEL_CONFIG"] == "/environment/kernel.yaml"
    engine_args = engine.args
    if isinstance(kernel_config, dict):
        assert engine_args.config.kernel.policy_config == kernel_config
        assert engine_args.config.kernel.config_path is None
    else:
        expected_path = str(Path(kernel_config).expanduser()) if kernel_config else None
        assert engine_args.config.kernel.config_path == expected_path
        assert engine_args.config.kernel.policy_config is None
    plugin_args = engine_args.plugin_args
    plugin_cfg = plugin_args.config
    assert engine_args.config.device.params_dtype is torch.bfloat16
    assert plugin_args.checkpoint_dir == "/rollout-checkpoint"
    assert plugin_cfg.chunk_size == 10
    assert plugin_cfg.max_action_dim == 32
    assert plugin_cfg.num_inference_steps == 3
    assert plugin_cfg.critic_action_chunk is None
    assert plugin_cfg.add_value_head
    assert plugin_cfg.value_after_vlm
    # Training keeps the actor's model and takes only the path from rollout.model.
    assert worker.model_cfg.num_action_chunks == (10 if only_eval else 5)
    assert transform_calls == [("/rollout-checkpoint", "pi05_libero", None)]
    assert engine.events[0] == "begin"
    assert engine.events[1][0] == "update"
    assert torch.equal(engine.events[1][1]["state_proj.weight"], trained_weight)
    assert engine.events[2] == ("finish", None)


@_requires_phyai
def test_phyai_eval_sends_the_preprocessed_observation_to_the_engine(monkeypatch):
    worker, engine, _ = _init_phyai_worker(monkeypatch, _phyai_cfg(only_eval=True))
    env_obs = _phyai_env_obs()
    engine.result = _phyai_rollout_result().actions

    actions, result = inspect.unwrap(PhyAIRolloutWorker.predict)(
        worker, env_obs, mode="eval"
    )

    (request,) = engine.requests
    assert torch.equal(request.input_ids, torch.arange(8).expand(2, -1))
    assert torch.equal(request.lang_lens, torch.tensor([4, 5]))
    assert request.pixel_values.shape[1] == 2
    assert request.pixel_values.dtype is torch.float32
    assert request.pixel_values.is_contiguous()
    for index, images in enumerate((env_obs["main_images"], env_obs["wrist_images"])):
        normalized = images.to(torch.float32) / 255 * 2 - 1
        assert torch.equal(
            request.pixel_values[:, index], normalized.permute(0, 3, 1, 2)
        )
    normalized_state = env_obs["states"] / 10
    assert torch.equal(
        actions, engine.result[:, :5, :7] + normalized_state[:, :1, None]
    )
    assert result["prev_logprobs"] is None
    assert result["prev_values"] is None


@_requires_phyai
def test_phyai_train_predict_returns_the_actor_replay_contract(monkeypatch):
    batch_size = 2
    cfg = _phyai_cfg(
        openpi={"noise_method": "flow_sde", "noise_level": 0.5, "ignore_last": True}
    )
    worker, engine, _ = _init_phyai_worker(monkeypatch, cfg)
    env_obs = _phyai_env_obs(batch_size)
    rollout_result = _phyai_rollout_result(batch_size)
    engine.result = rollout_result

    def select_denoise_step(low, high):
        # ignore_last leaves the final of the three steps out of the draw.
        assert (low, high) == (0, 1)
        return 1

    monkeypatch.setattr(phyai_rollout_worker.random, "randint", select_denoise_step)

    actions, result = inspect.unwrap(PhyAIRolloutWorker.predict)(
        worker, env_obs, mode="train"
    )

    normalized_state = env_obs["states"] / 10
    model_actions = rollout_result.actions
    expected_actions = model_actions[:, :5, :7] + normalized_state[:, :1, None]
    (request,) = engine.requests
    assert request.pixel_values.dtype is torch.float32
    assert request.noise is None
    assert request.step_noise is None
    torch.testing.assert_close(
        request.sigmas, torch.tensor([[0.0, math.sqrt(0.5), 0.0]]).expand(2, -1)
    )
    assert actions.shape == (batch_size, 5, 7)
    assert torch.equal(actions, expected_actions)
    assert torch.equal(
        result["prev_logprobs"], rollout_result.transition_logprobs[:, 1, :5, :7]
    )
    assert torch.equal(result["prev_values"], torch.tensor([[1.0], [2.0]]))
    forward_inputs = result["forward_inputs"]
    assert torch.equal(forward_inputs["chains"], rollout_result.chains)
    assert forward_inputs["denoise_inds"].eq(1).all()
    assert torch.equal(
        forward_inputs["obs_state"],
        torch.nn.functional.pad(normalized_state, (0, 24)),
    )
    assert torch.equal(
        forward_inputs["tokenized_prompt"], torch.arange(8).expand(2, -1)
    )
    assert torch.equal(
        forward_inputs["tokenized_prompt_mask"],
        torch.arange(8)[None] < torch.tensor([[4], [5]]),
    )
    assert torch.equal(forward_inputs["action"], actions.reshape(batch_size, -1))
    assert torch.equal(
        forward_inputs["model_action"], model_actions.reshape(batch_size, -1)
    )
    for key, image in zip(
        IMAGE_KEYS,
        (
            env_obs["main_images"],
            env_obs["wrist_images"],
            torch.zeros_like(env_obs["main_images"]),
        ),
        strict=True,
    ):
        assert torch.equal(
            forward_inputs[f"obs_image__{key}"], image.to(torch.float32) / 255 * 2 - 1
        )
        assert torch.equal(
            forward_inputs[f"obs_image_mask__{key}"],
            torch.full((batch_size,), key != IMAGE_KEYS[2]),
        )


@_requires_phyai
def test_phyai_train_predict_defaults_to_deterministic_denoising(monkeypatch):
    worker, engine, _ = _init_phyai_worker(monkeypatch, _phyai_cfg())
    engine.result = _phyai_rollout_result()

    inspect.unwrap(PhyAIRolloutWorker.predict)(worker, _phyai_env_obs(), mode="train")

    (request,) = engine.requests
    assert request.sigmas.eq(0).all()


@pytest.fixture
def phyai_example_cfg(monkeypatch):
    from hydra import compose, initialize_config_dir

    config_dir = Path(__file__).resolve().parents[2] / "examples/embodiment/config"
    monkeypatch.setenv("EMBODIED_PATH", str(config_dir.parent))
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        return compose(config_name="libero_spatial_ppo_openpi_pi05_phyai")


@pytest.mark.parametrize(
    ("path", "value"), [("env.train.chunk", 25), ("env.train.action_dim", 7)]
)
def test_world_model_env_must_match_the_policy_action_shape(monkeypatch, path, value):
    from hydra import compose, initialize_config_dir

    config_dir = Path(__file__).resolve().parents[2] / "examples/embodiment/config"
    monkeypatch.setenv("EMBODIED_PATH", str(config_dir.parent))
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        cfg = compose(config_name="bwm_robotwin_adjust_bottle_ppo_openpi_pi05")
    OmegaConf.update(cfg, path, value)

    with pytest.raises(ValueError, match=f"Expected {path} to equal"):
        validate_embodied_cfg(cfg)


@pytest.mark.cpu_only
def test_phyai_example_config_validates_and_shares_the_actor_checkpoint(
    phyai_example_cfg,
):
    validate_embodied_cfg(phyai_example_cfg)

    assert (
        phyai_example_cfg.rollout.model.model_path
        == phyai_example_cfg.actor.model.model_path
    )


def test_phyai_training_requires_bucket_weight_sync(phyai_example_cfg):
    phyai_example_cfg.weight_syncer.type = "patch"

    with pytest.raises(AssertionError, match="weight_syncer.type='bucket'.*'patch'"):
        validate_embodied_cfg(phyai_example_cfg)


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("algorithm.loss_type", "embodied_dagger"),
        ("algorithm.adv_type", "opd"),
    ],
)
def test_phyai_training_rejects_unsupported_algorithms(phyai_example_cfg, path, value):
    if path == "algorithm.adv_type":
        phyai_example_cfg.algorithm.recompute_logprobs = False
    OmegaConf.update(phyai_example_cfg, path, value)

    with pytest.raises(AssertionError, match=f"rollout_backend='phyai', got '{value}'"):
        validate_embodied_cfg(phyai_example_cfg)


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        ("actor.model.add_value_head", False, "add_value_head=True"),
        ("actor.model.openpi.value_after_vlm", False, "value_after_vlm=True"),
        ("actor.model.openpi.value_vlm_mode", "last_token", "'last_token'"),
        ("actor.model.openpi.joint_logprob", True, "joint_logprob=False"),
        ("actor.model.openpi.noise_method", "flow_noise", "got 'flow_noise'"),
        ("actor.model.openpi.noise_level", -0.1, "noise_level.*got -0.1"),
        ("actor.model.openpi.noise_level", float("nan"), "noise_level.*got nan"),
        ("actor.model.openpi.num_images_in_input", 1, "num_images_in_input=2"),
    ],
)
def test_phyai_training_validates_the_actor_model(
    phyai_example_cfg, path, value, message
):
    OmegaConf.update(phyai_example_cfg, path, value)

    with pytest.raises(AssertionError, match=message):
        validate_embodied_cfg(phyai_example_cfg)


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        ("pi05", False, "model.pi05=True"),
        ("openpi.paligemma_variant", "gemma_3b", "paligemma_variant='gemma_2b'"),
        (
            "openpi.action_expert_variant",
            "gemma_1b",
            "action_expert_variant='gemma_300m'",
        ),
        ("openpi.num_images_in_input", 4, "num_images_in_input in \\[1, 3\\]"),
    ],
)
def test_phyai_eval_validates_the_engine_plugin_model(
    phyai_example_cfg, path, value, message
):
    phyai_example_cfg.runner.only_eval = True
    OmegaConf.update(phyai_example_cfg.rollout.model, path, value)

    with pytest.raises(AssertionError, match=message):
        validate_embodied_cfg(phyai_example_cfg)


def test_phyai_eval_requires_a_nonempty_openpi_config_name(phyai_example_cfg):
    phyai_example_cfg.runner.only_eval = True
    phyai_example_cfg.rollout.model.openpi.config_name = ""

    with pytest.raises(ValueError, match="rollout.model.openpi.config_name"):
        validate_embodied_cfg(phyai_example_cfg)


def test_phyai_rejects_unknown_serving_mode(phyai_example_cfg):
    OmegaConf.update(
        phyai_example_cfg,
        "rollout.phyai.serving_mode",
        "worker_http",
        force_add=True,
    )

    with pytest.raises(AssertionError, match="serving_mode"):
        validate_embodied_cfg(phyai_example_cfg)


def test_phyai_gateway_serving_mode_requires_eval_and_url(phyai_example_cfg):
    OmegaConf.update(
        phyai_example_cfg,
        "rollout.phyai.serving_mode",
        "gateway",
        force_add=True,
    )
    OmegaConf.update(
        phyai_example_cfg,
        "rollout.phyai.gateway_url",
        "http://localhost:30000",
        force_add=True,
    )

    with pytest.raises(AssertionError, match="only_eval"):
        validate_embodied_cfg(phyai_example_cfg)

    phyai_example_cfg.runner.only_eval = True
    OmegaConf.update(
        phyai_example_cfg,
        "rollout.phyai.gateway_url",
        "",
        force_add=True,
    )

    with pytest.raises(AssertionError, match="gateway_url"):
        validate_embodied_cfg(phyai_example_cfg)


def test_phyai_gateway_auto_launch_config_validation(phyai_example_cfg):
    phyai_example_cfg.runner.only_eval = True
    phyai_example_cfg.env.eval.total_num_envs = 64
    OmegaConf.update(
        phyai_example_cfg, "rollout.phyai.serving_mode", "gateway", force_add=True
    )
    OmegaConf.update(
        phyai_example_cfg, "rollout.phyai.gateway_url", None, force_add=True
    )
    OmegaConf.update(
        phyai_example_cfg,
        "rollout.phyai.server",
        {"plugin": "pi05"},
        force_add=True,
    )
    OmegaConf.update(
        phyai_example_cfg, "rollout.phyai.checkpoint_dir", "/ckpt", force_add=True
    )
    with pytest.raises(AssertionError, match="tokenizer_dir"):
        validate_embodied_cfg(phyai_example_cfg)

    OmegaConf.update(
        phyai_example_cfg, "rollout.phyai.tokenizer_dir", "/tok", force_add=True
    )
    OmegaConf.update(
        phyai_example_cfg, "rollout.phyai.max_batch_size", None, force_add=True
    )
    with pytest.raises(AssertionError, match="max_batch_size"):
        validate_embodied_cfg(phyai_example_cfg)

    OmegaConf.update(
        phyai_example_cfg, "rollout.phyai.max_batch_size", 8, force_add=True
    )
    validate_embodied_cfg(phyai_example_cfg)

    for invalid_batch in (0, -1, True):
        OmegaConf.update(
            phyai_example_cfg,
            "rollout.phyai.max_batch_size",
            invalid_batch,
            force_add=True,
        )
        with pytest.raises(AssertionError, match="max_batch_size"):
            validate_embodied_cfg(phyai_example_cfg)

    OmegaConf.update(
        phyai_example_cfg, "rollout.phyai.max_batch_size", None, force_add=True
    )
    OmegaConf.update(
        phyai_example_cfg,
        "rollout.phyai.gateway_url",
        "http://localhost:30000",
        force_add=True,
    )
    validate_embodied_cfg(phyai_example_cfg)


def test_dagger_worker_uses_model_training_window_and_default_chunk(tmp_path):
    from rlinf.data.datasets.dagger.dataset import RollingLeRobotDataset
    from rlinf.workers.actor.async_fsdp_dagger_policy_worker import (
        AsyncEmbodiedDAGGERFSDPPolicy,
    )

    worker = object.__new__(AsyncEmbodiedDAGGERFSDPPolicy)
    worker.cfg = OmegaConf.create(
        {
            "actor": {"model": {"num_action_chunks": 10, "num_frames": 17}},
            "algorithm": {"dagger": {"online_lerobot": {"data_path": str(tmp_path)}}},
        }
    )
    worker._build_lerobot_dataset()
    assert type(worker.dataset) is RollingLeRobotDataset
    assert (worker.dataset.chunk_size, worker.dataset.action_sequence_keys) == (
        10,
        ["actions"],
    )

    online_cfg = worker.cfg.algorithm.dagger.online_lerobot
    online_cfg.video_window_size = "${actor.model.num_frames}"
    worker._build_lerobot_dataset()
    assert (
        worker.dataset.chunk_size,
        worker.dataset.video_window_size,
        worker.dataset.action_sequence_keys,
        worker.cfg.actor.model.num_action_chunks,
    ) == (16, 17, ["actions", "expert_executed"], 10)

    online_cfg.video_window_size = 1
    with pytest.raises(ValueError, match="video_window_size must be >= 2"):
        worker._build_lerobot_dataset()


@pytest.mark.parametrize(("key", "value"), [("task", "dager"), ("action_mode", "wam")])
def test_cosmos3_rejects_invalid_modes(key, value):
    from rlinf.models.embodiment.cosmos3 import get_model as get_cosmos3_model

    with pytest.raises(ValueError, match=rf"{key}.*{value}"):
        get_cosmos3_model(OmegaConf.create({"task": "dagger", key: value}))


@pytest.mark.parametrize("dual_view", [False, True])
def test_cosmos3_dagger_joint_policy_round_trip(monkeypatch, dual_view):
    """Exercise Cosmos3 DAgger batch preparation and rollout round-trip without weights."""
    from rlinf.models.embodiment.cosmos3 import _guard_flash_attn_namespace
    from rlinf.models.embodiment.cosmos3.cosmos3_action_model import Cosmos3ActionModel

    if isinstance(sys.modules.get("imageio"), MagicMock):
        monkeypatch.delitem(sys.modules, "imageio")
    _guard_flash_attn_namespace()
    pytest.importorskip("cosmos_framework")
    from cosmos_framework.data.generator.action.action_processing import ActionProcessor

    class StubOmni(torch.nn.Linear):
        def _encode_vision_item(self, state):
            return state

    omni = StubOmni(1, 1)
    omni.tensor_kwargs, omni.tensor_kwargs_fp32 = {}, {}
    omni.config = SimpleNamespace(max_action_dim=64)
    omni.input_video_key, omni.input_caption_key = "video", "ai_caption"
    omni.vlm_tokenizer = MagicMock()
    omni.vlm_tokenizer.apply_chat_template.return_value = [1, 2]
    cfg = {
        "task": "dagger",
        "resolution": None,
        "seed": 123,
        "num_frames": 17,
        "num_action_chunks": 10,
        "shift": 7.0,
        "sft_cfg_dropout_rate": 0.0,
    }
    model = Cosmos3ActionModel(omni, model_cfg=cfg, ema_enabled=False)

    video = torch.zeros(1, 17, 3, 256, 256, dtype=torch.uint8)
    actions = torch.zeros(1, 16, 7)
    actions[..., 0], actions[..., 4], actions[..., 6] = 0.2, 0.1, 1.0
    executed = torch.ones(3, 16, dtype=torch.bool)
    executed[1, -1] = False
    executed[2] = False
    clips = video.expand(3, -1, -1, -1, -1)
    batch = model.prepare_lerobot_sft_batch(
        {
            "task": ["open the drawer"] * 3,
            "vision_images": clips,
            **({"vision_wrist_images": clips} if dual_view else {}),
            "actions": actions.expand(3, -1, -1),
            "expert_executed": executed,
        }
    )
    assert batch["mode"] == ["policy"] * 3
    assert batch["text_token_ids"][0][0].tolist() == [1, 2]
    assert [v.shape[1] for (v,) in batch["video"]] == [17, 1, 1]
    assert batch["sequence_plan"][0].condition_frame_indexes_vision == [0]
    assert batch["sequence_plan"][0].condition_frame_indexes_action == []
    assert batch["action"][0][0].shape == (16, 64)
    for (target,) in batch["action"][1:]:
        torch.testing.assert_close(target, batch["action"][0][0])

    def sample(inputs, **kwargs):
        assert inputs["mode"] == ["policy"]
        assert inputs["video"][0][0].shape[1] == 17
        assert inputs["sequence_plan"][0].condition_frame_indexes_vision == [0]
        messages = omni.vlm_tokenizer.apply_chat_template.call_args.args[0]
        assert inputs["ai_caption"] == [messages[0]["content"]]
        assert kwargs["shift"] == cfg["shift"] and kwargs["seed"] == [cfg["seed"]]
        return {
            "action": [
                ActionProcessor.postprocess_action(
                    batch["action"][0][0], inputs["action_processing_record"][0]
                )
            ]
        }

    omni.generate_samples_from_batch = sample
    obs = {"main_images": video[:, 0], "task_descriptions": ["open the drawer"]}
    if dual_view:
        obs["wrist_images"] = video[:, 0]
    predicted, info = model.predict_action_batch(obs, mode="train")
    torch.testing.assert_close(predicted, actions[:, :10])
    assert info["forward_inputs"]["model_action"].shape == (1, 16 * 64)


def test_cosmos3_weight_mapping_matches_wrapped_trainable_parameters():
    from rlinf.models.embodiment.cosmos3.weight_mapping import actor_to_sglang_key

    state_key = "omni.net.language_model.model.layers.0.self_attn.q_proj_moe_gen.weight"
    wrapped_key = state_key.replace(
        "layers.0.", "layers.0._checkpoint_wrapped_module._orig_mod."
    )
    assert actor_to_sglang_key(state_key) == "layers.0.self_attn.add_q_proj.weight"
    assert actor_to_sglang_key(wrapped_key) == actor_to_sglang_key(state_key)
    assert actor_to_sglang_key("omni.net_ema.language_model.weight") is None


def _cosmos3_sglang_cfg(batching_max_size=None):
    server = (
        {} if batching_max_size is None else {"batching_max_size": batching_max_size}
    )
    return OmegaConf.create(
        {
            "rollout": {
                "model": {"num_action_chunks": 16},
                "sglang": {"server": server},
            },
            "env": {"eval": {"env_type": "libero"}},
        }
    )


def test_cosmos3_sglang_requests_group_envs_by_prompt_up_to_the_server_batch():
    # The Cosmos3 server rejects a batch whose prompts tokenize to different
    # lengths, and one larger than its --batching-max-size.
    from rlinf.models.embodiment.cosmos3.sglang_adapter import Cosmos3SGLangAdapter

    adapter = Cosmos3SGLangAdapter(_cosmos3_sglang_cfg(batching_max_size=2), rank=0)
    tasks = ["pick the bowl", "open the drawer", "pick the bowl", "pick the bowl"]

    groups = adapter.request_groups({"task_descriptions": tasks})

    assert groups == [[0, 2], [3], [1]]


def test_cosmos3_sglang_requests_default_to_one_env_like_sglang():
    from rlinf.models.embodiment.cosmos3.sglang_adapter import Cosmos3SGLangAdapter

    adapter = Cosmos3SGLangAdapter(_cosmos3_sglang_cfg(), rank=0)

    groups = adapter.request_groups({"task_descriptions": ["a", "a", "a"]})

    assert groups == [[0], [1], [2]]


def test_sglang_request_groups_round_trip_to_env_order():
    from rlinf.models.embodiment.sglang_adapter import (
        gather_env_rows,
        select_env_rows,
    )

    env_obs = {
        "main_images": torch.arange(5).view(5, 1),
        "task_descriptions": ["a", "b", "a", "a", "b"],
        "wrist_images": None,
        "_rlinf_stage_id": 1,
    }
    groups = [[0, 2], [3], [1, 4]]

    parts = [select_env_rows(env_obs, group) for group in groups]
    assert parts[2]["task_descriptions"] == ["b", "b"]
    assert parts[0]["_rlinf_stage_id"] == 1 and parts[0]["wrist_images"] is None

    # Each "request" answers with its envs' rows; gathering restores env order.
    order = [index for group in groups for index in group]
    actions = gather_env_rows([p["main_images"] * 10 for p in parts], order)
    info = gather_env_rows([{"x": {"y": p["main_images"]}} for p in parts], order)
    assert torch.equal(actions, torch.arange(5).view(5, 1) * 10)
    assert torch.equal(info["x"]["y"], torch.arange(5).view(5, 1))


def test_cosmos3_sglang_response_keeps_every_env_in_input_order():
    # The action envelope carries one ``data`` entry per env of the request.
    from rlinf.models.embodiment.cosmos3.sglang_adapter import Cosmos3SGLangAdapter

    adapter = Cosmos3SGLangAdapter(_cosmos3_sglang_cfg(), rank=0)

    def entry(input_index, gripper):
        values = np.zeros((16, 12), dtype=np.float32)
        values[:, 3] = 1.0  # rot6d columns (1, 0, 0) and (0, 1, 0): no rotation
        values[:, 7] = 1.0
        values[:, 9] = gripper
        return {"input_index": input_index, "action": {"values": values}}

    actions, _ = adapter.decode_response(
        {"data": [entry(1, 0.5), entry(0, -0.5)]}, state={}, mode="eval"
    )

    assert actions.shape == (2, 16, 7)
    assert torch.all(actions[0, :, 6] == -0.5)
    assert torch.all(actions[1, :, 6] == 0.5)


def test_select_env_rows_and_infer_batch_size_support_ndarray():
    from rlinf.models.embodiment.sglang_adapter import select_env_rows
    from rlinf.utils.obs_compression import infer_obs_batch_size

    env_obs = {
        "main_images": np.arange(12, dtype=np.uint8).reshape(4, 3),
        "task_descriptions": ["t0", "t1", "t2", "t3"],
    }
    assert infer_obs_batch_size(env_obs) == 4
    sliced = select_env_rows(env_obs, [3, 1])
    assert isinstance(sliced["main_images"], np.ndarray)
    assert np.array_equal(
        sliced["main_images"], np.array([[9, 10, 11], [3, 4, 5]], dtype=np.uint8)
    )
    assert sliced["task_descriptions"] == ["t3", "t1"]


def test_dreamzero_sglang_adapter_orders_by_input_index_and_per_env_reset_mask(
    monkeypatch,
):
    import importlib.util

    from rlinf.models.embodiment.sglang_adapter import RequestContext

    dz_path = (
        Path(__file__).resolve().parents[2]
        / "rlinf"
        / "models"
        / "embodiment"
        / "dreamzero"
        / "sglang_adapter.py"
    )
    dz_spec = importlib.util.spec_from_file_location(
        "rlinf.models.embodiment.dreamzero.sglang_adapter", dz_path
    )
    dz_module = importlib.util.module_from_spec(dz_spec)
    monkeypatch.setitem(
        sys.modules, "rlinf.models.embodiment.dreamzero.sglang_adapter", dz_module
    )
    dz_spec.loader.exec_module(dz_module)
    DreamZeroSGLangAdapter = dz_module.DreamZeroSGLangAdapter

    adapter = DreamZeroSGLangAdapter.__new__(DreamZeroSGLangAdapter)
    adapter.rank = 0
    adapter._model = "dreamzero"
    adapter._seed = 7
    adapter._unapply = lambda actions, _obs: actions
    adapter._actions_from_unapply = lambda actions: actions.numpy()

    payload = adapter._build_payload(
        {
            "state": np.zeros((3, 1, 7), dtype=np.float32),
            "_dreamzero_prompt_texts": ["p0", "p1", "p2"],
        },
        RequestContext(mode="eval", stage_id=0, reset=[False, True, False]),
    )
    assert payload["parameters"]["reset_mask"] == [False, True, False]

    with pytest.raises(ValueError, match="reset_mask length"):
        adapter._build_payload(
            {
                "state": np.zeros((3, 1, 7), dtype=np.float32),
                "_dreamzero_prompt_texts": ["p0", "p1", "p2"],
            },
            RequestContext(mode="eval", stage_id=0, reset=[True, False]),
        )

    actions, _ = adapter.decode_response(
        {
            "data": [
                {"input_index": 1, "action": {"values": np.full((2, 7), 2.0)}},
                {"input_index": 0, "action": {"values": np.full((2, 7), 1.0)}},
            ]
        },
        converted_obs={},
        mode="eval",
    )
    assert actions.shape == (2, 2, 7)
    assert torch.all(actions[0] == 1.0)
    assert torch.all(actions[1] == 2.0)


def test_cosmos3_validate_training_rejects_omitted_ema_enabled():
    from rlinf.models.embodiment.cosmos3.sglang_adapter import Cosmos3SGLangAdapter

    model_cfg = {
        "model_type": "cosmos3",
        "model_variant": "edge",
        "num_action_chunks": 16,
        "action_dim": 7,
        "raw_action_dim": 10,
        "action_mode": "frame_wise_relative",
        "domain_name": "libero",
        "domain_id": None,
        "action_view_point": "ego_view",
        "action_normalization": "quantile_rot",
        "action_stats_path": "/tmp/stats.json",
        "size": [256, 256],
        "resolution": "256",
        "num_frames": 1,
        "fps": 20,
        "action_fps": 20,
        "num_inference_steps": 30,
        "shift": 10.0,
        "noise_level": 0.7,
        "prompt_bytes": 128,
        "tokenizer_path": "/tmp/tok",
    }
    cfg = OmegaConf.create(
        {
            "algorithm": {
                "adv_type": "grpo",
                "loss_type": "embodied_nft",
                "nft_xcur_source": "resample",
                "nft_target_space": "x0",
                "entropy_bonus": 0,
                "kl_beta": 0,
            },
            "actor": {"model": dict(model_cfg)},
            "rollout": {"model": dict(model_cfg)},
        }
    )
    with pytest.raises(ValueError, match="ema_enabled=false"):
        Cosmos3SGLangAdapter.validate_training(cfg)


def test_cosmos3_flow_sde_transition_and_action_model_cpu_paths(monkeypatch):
    from types import SimpleNamespace

    from rlinf.models.embodiment.base_policy import ForwardType
    from rlinf.models.embodiment.cosmos3.cosmos3_action_model import (
        Cosmos3ActionModel,
        flow_sde_transition,
    )
    from rlinf.models.embodiment.cosmos3.cosmos3_policy import encode_prompts

    x_t = torch.zeros(2, 4)
    vel = torch.ones(2, 4)
    mean, std = flow_sde_transition(
        x_t, vel, torch.tensor([[1.0], [1.0]]), torch.tensor([[0.5], [0.5]]), 0.5
    )
    assert torch.isfinite(mean).all() and torch.isfinite(std).all()
    assert (std > 0).all()
    with pytest.raises(ValueError, match="strictly decrease"):
        flow_sde_transition(
            x_t, vel, torch.tensor([[0.5], [0.5]]), torch.tensor([[0.5], [0.5]]), 0.5
        )

    class _StubOmni(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))
            self.tensor_kwargs = {"device": torch.device("cpu"), "dtype": torch.float32}
            self.tensor_kwargs_fp32 = {
                "device": torch.device("cpu"),
                "dtype": torch.float32,
            }
            self.config = SimpleNamespace(
                ema=SimpleNamespace(enabled=False),
                sound_gen=False,
                max_action_dim=12,
                rectified_flow_inference_config=SimpleNamespace(
                    num_train_timesteps=1000
                ),
            )
            self.input_video_key = "video"

        def _encode_vision_item(self, state, *args, **kwargs):
            return state

        def _prepare_inference_data(self, batch, seed):
            n = len(seed)
            clean = SimpleNamespace(x0_tokens_action=[torch.zeros(2, 12)])
            initial = [torch.zeros(28) for _ in range(n)]
            reference = [torch.zeros(28) for _ in range(n)]
            mask = [torch.cat([torch.ones(4), torch.zeros(24)]) for _ in range(n)]
            return None, clean, None, None, initial, reference, mask, True

        def _get_velocity(self, noise_x, **kwargs):
            del kwargs
            return [torch.full_like(x, 0.25) for x in noise_x]

        def generate_samples_from_batch(self, batch, seed, **kwargs):
            del batch, kwargs
            actions = []
            for _ in seed:
                val = torch.zeros(2, 10)
                val[:, 3] = 1.0
                val[:, 7] = 1.0
                actions.append(val)
            return {"action": actions}

    model_cfg = {
        "num_action_chunks": 2,
        "raw_action_dim": 10,
        "action_dim": 7,
        "num_inference_steps": 2,
        "shift": 1.0,
        "noise_level": 0.5,
        "size": "16x16",
        "action_normalization": "none",
        "prompt_bytes": 32,
    }
    policy = Cosmos3ActionModel(_StubOmni(), model_cfg=model_cfg, ema_enabled=False)
    monkeypatch.setattr(policy, "_build_batch", lambda images, prompts, device=None: {})

    images = torch.zeros(2, 16, 16, 3, dtype=torch.uint8)
    prompts = encode_prompts(["pick cup", "place cup"], width=32)

    actions, replay = policy.sample_train_actions(images, prompts)
    assert len(actions) == 2 and actions[0].shape == (2, 10)
    assert replay["forward_inputs"]["nft_joint_x0"].shape == (2, 28)

    nft_out = policy(
        forward_type=ForwardType.NFT,
        forward_inputs=replay["forward_inputs"],
        nft_inputs={
            "x_t": torch.zeros(2, 2, 10),
            "timesteps": torch.tensor([0.5, 0.5]),
        },
    )
    assert nft_out["v_theta"].shape == (2, 2, 10)
    assert torch.allclose(nft_out["v_theta"], torch.full((2, 2, 10), 0.25))

    eval_actions = policy.generate_eval_actions(images, prompts)
    assert len(eval_actions) == 2 and eval_actions[0].shape == (2, 10)

    env_obs = {
        "main_images": torch.zeros(2, 16, 16, 3, dtype=torch.uint8),
        "task_descriptions": ["pick cup", "place cup"],
    }
    pred_eval, eval_info = policy.predict_action_batch(env_obs, mode="eval")
    assert pred_eval.shape == (2, 2, 7)
    assert eval_info["forward_inputs"]["action"].shape == (2, 14)

    pred_train, train_info = policy.predict_action_batch(env_obs, mode="train")
    assert pred_train.shape == (2, 2, 7)
    assert train_info["forward_inputs"]["nft_x0"].shape == (2, 2, 10)


def test_cosmos3_load_diffusers_checkpoint_validates_action_and_target_keys(
    tmp_path, monkeypatch
):
    from types import ModuleType, SimpleNamespace

    from rlinf.models.embodiment.cosmos3.checkpoint_loader import (
        _load_diffusers_checkpoint,
    )

    cf_pkg = ModuleType("cosmos_framework")
    cf_pkg.__path__ = []  # type: ignore[attr-defined]
    cf_inf = ModuleType("cosmos_framework.inference")
    cf_inf.__path__ = []  # type: ignore[attr-defined]
    cf_model = ModuleType("cosmos_framework.inference.model")

    state = {"is_diffusers": False, "weight_map": {}, "loaded_keys": set()}

    class _Planner:
        def __init__(self, path):
            del path

        def _normalize_target_state_dict(self, sd):
            return dict(sd)

        def _build_remapped_state_dict(self, target_sd):
            del target_sd
            return ({}, set(state["loaded_keys"]))

    cf_model._is_diffusers_checkpoint = lambda p: state["is_diffusers"]
    cf_model._diffusers_weight_map = lambda p: state["weight_map"]
    cf_model._DiffusersLoadPlanner = _Planner
    cf_model._DiffusersHuggingFaceStorageReader = lambda p: object()

    monkeypatch.setitem(sys.modules, "cosmos_framework", cf_pkg)
    monkeypatch.setitem(sys.modules, "cosmos_framework.inference", cf_inf)
    monkeypatch.setitem(sys.modules, "cosmos_framework.inference.model", cf_model)

    dummy_model = SimpleNamespace(net=torch.nn.Linear(2, 2, bias=False))

    with pytest.raises(ValueError, match="missing model_index.json"):
        _load_diffusers_checkpoint(dummy_model, tmp_path)

    state["is_diffusers"] = True
    state["weight_map"] = {"transformer.weight": "shard.safetensors"}
    with pytest.raises(ValueError, match="missing trained action weights"):
        _load_diffusers_checkpoint(dummy_model, tmp_path)

    state["weight_map"] = {
        "transformer.action_modality_embed": "s",
        "transformer.action_proj_in.fc.weight": "s",
        "transformer.action_proj_out.fc.weight": "s",
    }
    state["loaded_keys"] = set()
    with pytest.raises(ValueError, match="must cover every model tensor"):
        _load_diffusers_checkpoint(dummy_model, tmp_path)


def test_hf_rollout_prepare_for_inference_guards_non_base_policy(monkeypatch):
    from rlinf.models.embodiment.base_policy import BasePolicy
    from rlinf.workers.rollout.hf import huggingface_worker as hf_mod

    class _NonBasePolicyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(2, 2)

    class _BasePolicyStub(torch.nn.Module, BasePolicy):
        def __init__(self):
            super().__init__()
            self.prepared_device = None

        def prepare_for_inference(self, device):
            self.prepared_device = device

        def default_forward(self, *args, **kwargs):
            return None

        def predict_action_batch(self, *args, **kwargs):
            return None, {}

    for model, expect_prepared in (
        (_NonBasePolicyModel(), False),
        (_BasePolicyStub(), True),
    ):
        worker = hf_mod.MultiStepRolloutWorker.__new__(hf_mod.MultiStepRolloutWorker)
        worker.cfg = OmegaConf.create(
            {
                "runner": {"ckpt_path": None},
                "rollout": {
                    "model": {"model_type": "openpi", "precision": "fp32"},
                    "rlt_feature_model": None,
                },
            }
        )
        worker.model_cfg = worker.cfg.rollout.model
        worker.enable_prefix = False
        worker.enable_opd = False
        worker.enable_cuda_graph = False
        worker.value_only_bootstrap = False
        worker.enable_offload = False
        worker.expert_model = None
        worker.torch_device_type = "cpu"
        worker.device = 0
        worker.setup_sample_params = lambda: None
        monkeypatch.setattr(hf_mod, "get_model", lambda cfg: model)
        monkeypatch.setattr(
            hf_mod.PrefixRolloutRuntime,
            "build",
            staticmethod(lambda cfg, m, device=None: None),
        )
        worker.init_worker()
        if expect_prepared:
            assert model.prepared_device == torch.device("cpu:0")
        else:
            assert not hasattr(model, "prepare_for_inference")


# --- OpenWAM checkpoint export ---------------------------------------------


def _make_source(tmp_path: Path) -> Path:
    source = tmp_path / "openwam-sft"
    (source / "tokenizer").mkdir(parents=True)
    (source / "tokenizer" / "tokenizer.json").write_text("{}")
    (source / "config.yaml").write_text("model:\n  architecture: dual_system\n")
    np.save(source / "normalization_stats.npy", np.zeros(3, dtype=np.float32))
    save_file(
        {
            "action_backbone.weight": torch.zeros(2, 2),
            "video_backbone.bias": torch.zeros(2),
            "vlm_backbone.ignored": torch.zeros(1),
        },
        str(source / "checkpoint_step_30000.safetensors"),
    )
    return source


def _make_rlinf_checkpoint(tmp_path: Path, extra: dict | None = None) -> Path:
    step_dir = tmp_path / "results" / "checkpoints" / "global_step_7"
    (step_dir / "actor" / "model_state_dict").mkdir(parents=True)
    state = {
        "architecture.action_backbone.weight": torch.full((2, 2), 3.0),
        "architecture.video_backbone.bias": torch.full((2,), 4.0),
        "architecture.vlm_backbone.ignored": torch.ones(1),
    }
    state.update(extra or {})
    torch.save(state, step_dir / "actor" / "model_state_dict" / "full_weights.pt")
    return step_dir


def test_openwam_compose_fills_every_camera_slot():
    """Head on top, left/right wrists below; single-view crops to the canvas."""
    pytest.importorskip("openwam.dataloader.transforms.multiview")
    from PIL import Image

    from rlinf.models.embodiment.openwam.processing import (
        _compose_observation_image,
    )

    def solid(color, size=(64, 48)):
        return np.full((size[1], size[0], 3), color, dtype=np.uint8)

    head = Image.fromarray(solid((255, 0, 0)))
    wrists = np.stack([solid((0, 255, 0)), solid((0, 0, 255))])  # [2, H, W, 3]
    layout = ["head_camera", "left_camera", "right_camera"]
    image = _compose_observation_image(
        head, wrists, multiview=True, camera_layout=layout, height=384, width=320
    )
    array = np.asarray(image)
    assert array.shape == (384, 320, 3)
    assert tuple(array[100, 160]) == (255, 0, 0)
    assert tuple(array[320, 80]) == (0, 255, 0)
    assert tuple(array[320, 240]) == (0, 0, 255)
    # One wrist camera only: the right slot stays black, as in the dataset reader.
    array = np.asarray(
        _compose_observation_image(
            head, wrists[0], multiview=True, camera_layout=layout, height=384, width=320
        )
    )
    assert tuple(array[320, 80]) == (0, 255, 0) and tuple(array[320, 240]) == (0, 0, 0)
    single = _compose_observation_image(
        Image.fromarray(solid((9, 9, 9), size=(640, 480))),
        None,
        multiview=False,
        camera_layout=layout,
        height=384,
        width=320,
    )
    assert single.size == (320, 384)


def test_openwam_sft_recipe_builds_on_cpu_and_rejects_rl(monkeypatch):
    """The SFT preset defers device placement to FSDP; RL recipes are refused."""
    import hydra

    from rlinf.config import validate_embodied_cfg, validate_sft_cfg

    repo = Path(__file__).resolve().parents[2]
    with hydra.initialize_config_dir(
        version_base="1.1", config_dir=str(repo / "examples/sft/config")
    ):
        cfg = hydra.compose(config_name="libero_sft_openwam")
    assert cfg.actor.model.load_to_device is False
    assert cfg.cluster.component_placement.actor == "0-7"
    assert cfg.actor.global_batch_size == 8
    assert cfg.actor.fsdp_config.gradient_checkpointing is True
    # fp32 master weights: bf16 ones round away nearly every update at lr=1e-6.
    assert cfg.actor.model.precision == "fp32"
    assert cfg.actor.fsdp_config.mixed_precision.param_dtype == "bf16"
    # One FSDP unit (see OpenWAMPolicy); FSDP2 avoids FSDP1's full-precision
    # unsharded flat parameter that does not fit for 12B parameters in fp32.
    assert cfg.actor.fsdp_config.strategy == "fsdp2"
    assert list(cfg.actor.fsdp_config.wrap_policy.module_classes_to_wrap) == [
        "ResidualBlock"
    ]
    assert validate_sft_cfg(cfg) is cfg

    rl_cfg = OmegaConf.create(
        {
            "runner": {"task_type": "embodied", "only_eval": False},
            "actor": {"model": {"model_type": "openwam"}},
            "rollout": {"model": {"model_type": "openwam"}},
            "algorithm": {},
        }
    )
    with pytest.raises(ValueError, match="RL training with the OpenWAM policy"):
        validate_embodied_cfg(rl_cfg)


@pytest.mark.parametrize("name", ["mixture_sft_openwam"])
def test_openwam_dataset_sft_recipes_inherit_the_libero_recipe(name):
    """The mixture recipe only changes paths and the experiment name."""
    import hydra

    from rlinf.config import validate_sft_cfg

    repo = Path(__file__).resolve().parents[2]
    with hydra.initialize_config_dir(
        version_base="1.1", config_dir=str(repo / "examples/sft/config")
    ):
        cfg = hydra.compose(config_name=name)
        base = hydra.compose(config_name="libero_sft_openwam")
    assert validate_sft_cfg(cfg) is cfg
    assert cfg.runner.logger.experiment_name == name
    assert str(cfg.data.train_data_paths).startswith("/path/to/")
    assert cfg.data.train_data_paths != base.data.train_data_paths
    assert str(cfg.actor.model.model_path).startswith("/path/to/")
    assert cfg.actor.model.precision == "fp32"
    assert cfg.actor.model.load_to_device is False
    assert cfg.actor.fsdp_config.strategy == "fsdp2"
    assert cfg.actor.optim.lr == base.actor.optim.lr


def test_openwam_libero_sft_smoke_recipe_validates(monkeypatch):
    """The e2e SFT smoke reads CI assets and keeps the recipe's FSDP2 layout."""
    import hydra

    from rlinf.config import validate_sft_cfg

    repo = Path(__file__).resolve().parents[2]
    # The smoke resolves the SFT presets through ${oc.env:REPO_PATH}.
    monkeypatch.setenv("REPO_PATH", str(repo))
    with hydra.initialize_config_dir(
        version_base="1.1", config_dir=str(repo / "tests/e2e_tests/sft")
    ):
        cfg = hydra.compose(config_name="libero_sft_openwam")
    with hydra.initialize_config_dir(
        version_base="1.1", config_dir=str(repo / "examples/sft/config")
    ):
        recipe = hydra.compose(config_name="libero_sft_openwam")
    assert validate_sft_cfg(cfg) is cfg
    assert cfg.runner.max_steps == 1
    assert str(cfg.actor.model.model_path).startswith("/workspace/dataset/")
    assert str(cfg.data.train_data_paths).startswith("/workspace/dataset/")
    assert cfg.actor.fsdp_config.strategy == recipe.actor.fsdp_config.strategy
    assert (
        cfg.actor.fsdp_config.wrap_policy.module_classes_to_wrap
        == recipe.actor.fsdp_config.wrap_policy.module_classes_to_wrap
    )


def test_openwam_get_model_requires_model_config_path():
    """The model factory reports a role-neutral missing checkpoint field."""
    from rlinf.models.embodiment.openwam import get_model

    with pytest.raises(ValueError, match="model_path.*model config"):
        get_model(OmegaConf.create({}))


def test_openwam_get_model_honors_load_to_device(monkeypatch):
    """SFT builds the policy on the CPU for FSDP; rollout loads straight to the device."""
    from rlinf.models.embodiment import openwam as openwam_module

    seen, retargets = [], []

    def fake_from_checkpoint(cls, **kwargs):
        seen.append(kwargs)
        policy = torch.nn.Module()
        policy.retarget_runtime_device = MagicMock()
        retargets.append(policy.retarget_runtime_device)
        return policy

    monkeypatch.setattr(
        OpenWAMPolicy, "from_checkpoint", classmethod(fake_from_checkpoint)
    )
    cfg = OmegaConf.create(
        {
            "model_path": "/ckpt",
            "device": "cuda:1",
            "load_to_device": False,
            "num_frames": 33,
            "openwam": {"inference_horizon": 10},
        }
    )
    openwam_module.get_model(cfg, torch.bfloat16)
    cfg.load_to_device = True
    openwam_module.get_model(cfg, torch.bfloat16)
    assert [call["device"] for call in seen] == ["cpu", "cuda:1"]
    assert seen[0]["inference_horizon"] == 10
    assert seen[0]["torch_dtype"] == torch.bfloat16
    # The CPU-built policy still prepares inputs on the accelerator FSDP uses.
    retargets[0].assert_called_once_with(torch.device("cuda:1"))
    retargets[1].assert_not_called()


def test_openwam_retarget_runtime_device_updates_cached_devices():
    """Retargeting rewrites OpenWAM's cached devices and leaves weights alone."""
    video = SimpleNamespace(_device=torch.device("cpu"))
    architecture = SimpleNamespace(
        action_dim=10,
        _device=torch.device("cpu"),
        backbones={"video": video, "vlm": SimpleNamespace()},
    )
    policy = OpenWAMPolicy(
        SimpleNamespace(architecture=architecture),
        num_frames=33,
        height=8,
        width=8,
        denoise_steps=2,
    )
    policy.retarget_runtime_device("cuda:3")
    assert architecture._device == torch.device("cuda:3")
    assert video._device == torch.device("cuda:3")
    assert not hasattr(architecture.backbones["vlm"], "_device")


def test_openwam_from_checkpoint_disables_video_decode(tmp_path, monkeypatch):
    """The engine reads decode_video from the top-level cfg.optimization only."""
    import sys

    from omegaconf import OmegaConf

    class _Architecture(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1, dtype=torch.bfloat16))
            self.frozen = torch.nn.Dropout(p=0.5)
            self._dtype = torch.bfloat16
            self.calls = []

        def freeze_modules(self, names):
            self.calls.append(("freeze", list(names)))
            return list(names)

        def init_training_schedulers(self, num_timesteps):
            self.calls.append(("schedulers", num_timesteps))

        def set_training_runtime(self, **kwargs):
            self.calls.append(("runtime", kwargs))

    engines = []

    class _Engine:
        def __init__(self, cfg, architecture):
            self.cfg, self.architecture = cfg, architecture
            engines.append(self)

    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.yaml").write_text(
        "model:\n  video_backbone:\n    encoder:\n      name: wan22_vae\n"
    )
    loaded_cfg = OmegaConf.create(
        {
            "model": {"freeze": ["frozen"]},
            "dataloader": {"num_frames": 33, "video_stride": 4},
            "inference": {},
        }
    )
    deploy = ModuleType("openwam.deploy")
    deploy.JointInferenceEngine = _Engine
    deploy.load_from_checkpoint_dir = lambda path, device, ckpt_name: (
        loaded_cfg,
        _Architecture(),
    )
    monkeypatch.setitem(sys.modules, "openwam", ModuleType("openwam"))
    monkeypatch.setitem(sys.modules, "openwam.deploy", deploy)

    policy = OpenWAMPolicy.from_checkpoint(
        model_path=str(ckpt),
        ckpt_name=None,
        device="cpu",
        torch_dtype=torch.float32,
        num_frames=33,
        height=384,
        width=320,
        denoise_steps=4,
        runtime_dtype=torch.bfloat16,
    )
    cfg = engines[0].cfg
    # The engine reads the switch from the top-level optimization section.
    assert cfg.optimization.decode_video is False
    assert (cfg.inference.num_frames, cfg.inference.denoise_steps) == (33, 4)
    assert cfg.inference.video_num_frames == 9
    assert policy.architecture.calls[0] == ("freeze", ["frozen"])
    # precision reaches the weights: fp32 master weights for the SFT optimizer.
    assert next(policy.parameters()).dtype == torch.float32
    assert policy.architecture._dtype == torch.bfloat16
    policy.train()
    assert policy.architecture.frozen.training is False
    # RLinf's fsdp_config.gradient_checkpointing reaches OpenWAM's runtime flags
    # and keeps the checkpoint's timestep boundaries.
    policy.gradient_checkpointing_enable()
    kind, runtime = policy.architecture.calls[-1]
    assert kind == "runtime" and runtime["use_gradient_checkpointing"] is True
    assert runtime["max_timestep_boundary"] == 1.0

    # Eval recipes pass no runtime dtype: OpenWAM's cached input dtype must
    # follow the recast parameters instead of the checkpoint's training dtype.
    policy = OpenWAMPolicy.from_checkpoint(
        model_path=str(ckpt),
        ckpt_name=None,
        device="cpu",
        torch_dtype=torch.float32,
        num_frames=33,
        height=384,
        width=320,
        denoise_steps=4,
    )
    assert next(policy.parameters()).dtype == torch.float32
    assert policy.architecture._dtype == torch.float32


def test_openwam_export_rebuilds_native_checkpoint_dir(tmp_path):
    source = _make_source(tmp_path)
    step_dir = _make_rlinf_checkpoint(tmp_path)
    out = tmp_path / "exported"

    written = export_checkpoint(step_dir, source, out)

    assert written == out / "checkpoint_step_7.safetensors"
    exported = load_file(str(written))
    assert set(exported) == {"action_backbone.weight", "video_backbone.bias"}
    assert torch.equal(exported["action_backbone.weight"], torch.full((2, 2), 3.0))
    assert (out / "config.yaml").read_text() == (source / "config.yaml").read_text()
    assert (out / "tokenizer" / "tokenizer.json").is_file()
    assert (out / "normalization_stats.npy").is_file()
    assert np.array_equal(
        np.load(out / "normalization_stats.npy"), np.zeros(3, dtype=np.float32)
    )
    assert not list(out.glob("checkpoint_step_30000*"))
    assert not (out / "rlinf_value_head.pt").exists()

    # An explicit --normalization-stats file overrides the source checkpoint's stats.
    custom_stats = tmp_path / "custom_stats.npy"
    np.save(custom_stats, np.ones(3, dtype=np.float32))
    override_out = tmp_path / "exported-override"
    export_checkpoint(step_dir, source, override_out, normalization_stats=custom_stats)
    assert np.array_equal(
        np.load(override_out / "normalization_stats.npy"), np.ones(3, dtype=np.float32)
    )
    with pytest.raises(FileNotFoundError, match="Normalization stats file not found"):
        export_checkpoint(
            step_dir,
            source,
            tmp_path / "missing-stats-out",
            normalization_stats=tmp_path / "does_not_exist.npy",
        )
    # Keys outside architecture.* (for example an RL value head) are rejected.
    foreign = _make_rlinf_checkpoint(
        tmp_path / "foreign", {"value_head.0.weight": torch.ones(1, 8)}
    )
    with pytest.raises(ValueError, match="outside architecture"):
        export_checkpoint(foreign, source, tmp_path / "foreign-out")


def test_openwam_export_rejects_foreign_source(tmp_path):
    source = _make_source(tmp_path)
    step_dir = _make_rlinf_checkpoint(
        tmp_path, {"architecture.action_backbone.extra": torch.zeros(1)}
    )
    with pytest.raises(ValueError, match="differ from the source"):
        export_checkpoint(step_dir, source, tmp_path / "out")
    written = export_checkpoint(
        step_dir, source, tmp_path / "out", allow_key_mismatch=True
    )
    assert "action_backbone.extra" in load_file(str(written))


def test_openwam_export_links_assets_and_infers_step(tmp_path):
    source = _make_source(tmp_path)
    step_dir = _make_rlinf_checkpoint(tmp_path)
    assert infer_step(step_dir) == 7
    out = tmp_path / "linked"
    export_checkpoint(step_dir, source, out, step=12, link_assets=True)
    assert (out / "tokenizer").is_symlink()
    assert (out / "checkpoint_step_12.safetensors").is_file()
    # A bare weights file outside a global_step_N directory needs --step.
    bare = tmp_path / "weights.pt"
    bare.write_bytes(
        (step_dir / "actor" / "model_state_dict" / "full_weights.pt").read_bytes()
    )
    assert infer_step(bare) is None
    with pytest.raises(ValueError, match="--step"):
        export_checkpoint(bare, source, tmp_path / "nostep")
    written = export_checkpoint(bare, source, tmp_path / "bare", step=3)
    assert written.name == "checkpoint_step_3.safetensors"


@pytest.mark.parametrize("bad_rotation", [[0, 0, 0, 0, 0, 0], [1, 0, 0, 2, 0, 0]])
def test_openwam_libero_degenerate_rotation_keeps_orientation(bad_rotation):
    actions = np.zeros((1, 2, 10), dtype=np.float32)
    actions[..., :3] = [0.1, -0.2, 0.3]
    actions[..., 9] = 0.75
    actions[0, 0, 3:9] = [1, 0, 0, 0, 1, 0]
    actions[0, 1, 3:9] = bad_rotation
    result = LiberoEnv.prepare_actions(
        actions,
        ActionContext(model_type="openwam", num_action_chunks=2, action_dim=10),
    )
    expected = np.broadcast_to([0.1, -0.2, 0.3, 0, 0, 0, -0.75], (1, 2, 7))
    np.testing.assert_allclose(result, expected, atol=1e-6)
    assert np.isfinite(result).all()


@pytest.mark.parametrize(
    "overrides",
    [
        [
            "rollout.model.num_action_chunks=0",
            "rollout.model.openwam.inference_horizon=0",
        ],
        [
            "rollout.model.num_action_chunks=0",
            "rollout.model.num_frames=1",
            "rollout.model.openwam.inference_horizon=null",
        ],
        [
            "rollout.model.num_action_chunks=-1",
            "rollout.model.openwam.inference_horizon=-1",
        ],
    ],
)
def test_openwam_eval_rejects_nonpositive_chunks(openwam_eval_recipe, overrides):
    from rlinf.config import validate_openwam_eval_cfg

    cfg = openwam_eval_recipe("libero_spatial_openwam_eval", overrides)
    with pytest.raises(ValueError, match="positive"):
        validate_openwam_eval_cfg(cfg)


@pytest.mark.parametrize(
    "bad_field,bad_value,message",
    [
        (
            "max_steps_per_rollout_epoch",
            605,
            "env.eval.envs.second.max_steps_per_rollout_epoch",
        ),
        ("env_type", "robotwin", "env.eval.envs.second.env_type"),
    ],
)
def test_openwam_eval_validates_each_environment(
    openwam_eval_recipe, bad_field, bad_value, message
):
    from rlinf.config import validate_openwam_eval_cfg

    cfg = openwam_eval_recipe("libero_spatial_openwam_eval")
    env_cfg = OmegaConf.to_container(cfg.env.eval, resolve=True)
    cfg.env.eval = {"envs": {"first": env_cfg, "second": env_cfg}}
    validate_openwam_eval_cfg(cfg)
    cfg.env.eval.envs.second[bad_field] = bad_value
    with pytest.raises(ValueError, match=message):
        validate_openwam_eval_cfg(cfg)


def test_openwam_eval_validation_rejects_inconsistent_recipes(openwam_eval_recipe):
    """Chunking, step budget and action bridge are checked before the model loads."""
    from rlinf.config import validate_cfg

    def validate(*overrides):
        cfg = openwam_eval_recipe("libero_spatial_openwam_eval", list(overrides))
        cfg.runner.task_type = "embodied_eval"
        return validate_cfg(cfg)

    validate()
    with pytest.raises(ValueError, match="num_action_chunks=10"):
        validate("rollout.model.num_action_chunks=32")
    with pytest.raises(ValueError, match="num_action_chunks=48"):
        validate(
            "rollout.model.openwam.inference_horizon=null",
            "rollout.model.num_frames=49",
        )
    with pytest.raises(ValueError, match="multiple of"):
        validate("env.eval.max_steps_per_rollout_epoch=605")


@pytest.mark.parametrize(
    "config_name,algorithm_name,actor_head,critic_head,num_q_heads,overrides",
    [
        (
            "maniskill_prefix_stage2_td3_mlp_steam",
            "td3",
            "deterministic_mlp",
            "multi_q_mlp",
            2,
            [],
        ),
        (
            "maniskill_rlt_stage2_td3_mlp",
            "td3",
            "deterministic_mlp",
            "multi_q_mlp",
            2,
            [],
        ),
        (
            "maniskill_rlt_stage2_ac_mlp",
            "ac",
            "fixed_std_mlp",
            "multi_q_mlp",
            2,
            [],
        ),
        (
            "maniskill_rlt_stage2_ac_mlp",
            "ac",
            "fixed_std_mlp",
            "multi_q_mlp",
            4,
            ["actor.model.critic_head.num_q_heads=4"],
        ),
    ],
)
def test_maniskill_prefix_configs_build_policy_and_losses(
    monkeypatch,
    config_name,
    algorithm_name,
    actor_head,
    critic_head,
    num_q_heads,
    overrides,
):
    from hydra import compose, initialize_config_dir

    root = Path(__file__).resolve().parents[2]
    monkeypatch.setenv("EMBODIED_PATH", str(root / "examples/embodiment"))
    with initialize_config_dir(
        config_dir=str(root / "examples/embodiment/config"), version_base="1.1"
    ):
        cfg = compose(
            config_name=config_name,
            overrides=[
                *overrides,
                "+actor.model.load_to_device=false",
                "+rollout.model.load_to_device=false",
            ],
        )
    OmegaConf.resolve(cfg)
    assert cfg.algorithm.name == algorithm_name
    assert cfg.algorithm.loss_type == "prefix_off_policy"
    assert cfg.algorithm.entropy_tuning.alpha_type == "fixed_alpha"
    assert cfg.algorithm.entropy_tuning.initial_alpha == 0.0
    assert cfg.actor.model.actor_head.name == actor_head
    assert cfg.actor.model.critic_head.name == critic_head

    algorithm = build_prefix_off_policy_algorithm(cfg)
    model = get_model(cfg.actor.model)
    rollout_model = get_model(cfg.rollout.model)
    rollout_model.load_state_dict(model.state_dict())
    assert isinstance(model, PrefixPolicy)
    assert algorithm.num_q_heads == num_q_heads
    model_cfg = cfg.actor.model
    obs = {
        "z_rl": torch.randn(2, model_cfg.z_dim),
        "proprio": torch.randn(2, model_cfg.proprio_dim),
        "ref_chunk": torch.zeros(
            2, model_cfg.ref_num_action_chunks, model_cfg.action_dim
        ),
    }
    actions, _ = model.predict_action_batch(obs, mode="eval")
    rollout_actions, _ = rollout_model.predict_action_batch(obs, mode="eval")
    assert actions.shape == (2, model_cfg.num_action_chunks, model_cfg.action_dim)
    torch.testing.assert_close(rollout_actions, actions)
    assert torch.isfinite(actions).all()
    assert (actions.abs() <= 1.0).all()

    context = SimpleNamespace(
        model=model,
        target_model=copy.deepcopy(model).eval().requires_grad_(False),
        torch_dtype=torch.float32,
        update_step=0,
    )
    batch = {
        "curr_obs": obs,
        "next_obs": obs,
        "actions": actions.flatten(1),
        "rewards": torch.ones(2, model_cfg.num_action_chunks),
        "terminations": torch.zeros(2, model_cfg.num_action_chunks, dtype=torch.bool),
        "dones": torch.zeros(2, model_cfg.num_action_chunks, dtype=torch.bool),
    }
    critic_loss, _ = algorithm.critic_loss(context, batch)
    assert critic_loss.ndim == 0 and torch.isfinite(critic_loss)
    critic_loss.backward()
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in model.q_head.parameters()
    )
    model.zero_grad(set_to_none=True)
    model.set_critic_requires_grad(False)
    actor_loss, entropy, _ = algorithm.actor_loss(context, batch)
    assert actor_loss.ndim == 0 and torch.isfinite(actor_loss)
    assert entropy.ndim == 0 and torch.isfinite(entropy)
    actor_loss.backward()
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in model.actor_head.parameters()
    )


def _make_prefix_training_case(algorithm_name, critic_head):
    cfg = OmegaConf.create(
        {
            "actor": {
                "model": {
                    "action_dim": 2,
                    "num_action_chunks": 2,
                    "actor_head": {
                        "name": (
                            "fixed_std_mlp"
                            if algorithm_name == "ac"
                            else "deterministic_mlp"
                        ),
                        "hidden_dims": [8, 8],
                        "fixed_std": 0.2,
                        "noise_sigma": 0.1,
                    },
                    "critic_head": {
                        "name": critic_head,
                        "hidden_dims": [8, 8],
                        "num_q_heads": 2,
                    },
                }
            },
            "algorithm": {
                "name": algorithm_name,
                "gamma": 0.9,
                "rlt_transition_replay": True,
                "reference_dropout_prob": 0.3,
                "entropy_tuning": {"alpha_type": "fixed_alpha"},
                "actor_weight_schedule": {
                    "enable": True,
                    "warmup_updates": 2,
                    "ramp_updates": 4,
                    "warmup_bc_weight": 1.0,
                    "online_bc_weight": 0.2,
                    "warmup_q_weight": 0.0,
                    "online_q_weight": 1.0,
                },
            },
        }
    )
    model = PrefixPolicy(
        prefix_dim=4,
        proprio_dim=3,
        action_dim=2,
        num_action_chunks=2,
        ref_num_action_chunks=3,
        actor_head_cfg=cfg.actor.model.actor_head,
        critic_head_cfg=cfg.actor.model.critic_head,
    )

    def observation():
        return {
            "z_rl": torch.randn(3, 4),
            "proprio": torch.randn(3, 3),
            "ref_chunk": torch.randn(3, 3, 2),
        }

    batch = {
        "curr_obs": observation(),
        "next_obs": observation(),
        "actions": torch.randn(3, 4),
        "rewards": torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
        "terminations": torch.zeros(3, 2, dtype=torch.bool),
        "dones": torch.tensor([[False, False], [False, True], [True, False]]),
        "intervene_flags": torch.tensor([[False, True], [False, False], [True, True]]),
    }
    context = SimpleNamespace(
        cfg=cfg,
        model=model,
        target_model=copy.deepcopy(model).eval().requires_grad_(False),
        torch_dtype=torch.float32,
        update_step=3,
    )
    return build_prefix_off_policy_algorithm(cfg), context, batch


def test_prefix_algorithm_extends_only_losses_and_target_actions():
    from rlinf.algorithms.prefix_off_policy import (
        PrefixAlgorithmRequirements,
        PrefixOffPolicyAlgorithm,
    )
    from rlinf.models.embodiment.base_policy import ForwardType

    class ScaledCriticAlgorithm(PrefixOffPolicyAlgorithm):
        requirements = PrefixAlgorithmRequirements(actor_distribution="stochastic")

        def critic_loss(self, context, batch):
            loss, metrics = super().critic_loss(context, batch)
            return 2.0 * loss, metrics

        def actor_loss(self, context, batch):
            return self._actor_loss(
                context, batch, actor_agg_q="mean", apply_reference_dropout=False
            )

        def target_actions(self, context, next_obs):
            actions, _, _ = context.model(forward_type=ForwardType.SAC, obs=next_obs)
            return actions

    original, context, batch = _make_prefix_training_case("ac", "multi_q_mlp")
    algorithm = ScaledCriticAlgorithm(context.cfg)
    torch.manual_seed(7)
    original_loss, _ = original.critic_loss(context, batch)
    torch.manual_seed(7)
    critic_loss, _ = algorithm.critic_loss(context, batch)
    torch.testing.assert_close(critic_loss, 2.0 * original_loss)
    critic_loss.backward()
    context.model.zero_grad(set_to_none=True)
    context.model.set_critic_requires_grad(False)
    actor_loss, _, metrics = algorithm.actor_loss(context, batch)
    assert metrics["q_pi"] == pytest.approx(
        (metrics["q_value_0"] + metrics["q_value_1"]) / 2.0
    )
    actor_loss.backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in context.model.actor_head.parameters()
    )


@pytest.mark.parametrize("activation", ["relu", "tanh", "gelu"])
def test_multi_q_mlp_critic_accepts_only_activations_with_init_gain(activation):
    from rlinf.models.embodiment.mlp_policy.heads import build_prefix_critic

    cfg = OmegaConf.create({"activation": activation, "hidden_dims": [8]})
    if activation == "gelu":
        with pytest.raises(ValueError, match=r"\('relu', 'tanh'\), got 'gelu'"):
            build_prefix_critic("multi_q_mlp", state_dim=4, action_dim=2, cfg=cfg)
        return
    critic = build_prefix_critic("multi_q_mlp", state_dim=4, action_dim=2, cfg=cfg)
    assert critic(torch.zeros(3, 4), torch.zeros(3, 2)).shape == (3, 2)


@pytest.mark.parametrize("critic_head", ["multi_q_mlp", "cross_q_mlp"])
def test_prefix_policy_forward_types(critic_head):
    from rlinf.models.embodiment.base_policy import ForwardType

    _, context, batch = _make_prefix_training_case("td3", critic_head)
    model, obs = context.model, batch["curr_obs"]
    actions, log_probs, extra = model(
        forward_type=ForwardType.SAC, obs=obs, deterministic=True
    )
    assert actions.shape == batch["actions"].shape
    assert log_probs.shape[0] == actions.shape[0] and extra is None
    q = model(forward_type=ForwardType.SAC_Q, obs=obs, actions=batch["actions"])
    assert q.shape == (3, 2)
    current_q, next_q = model(
        forward_type=ForwardType.CROSSQ_Q,
        obs=obs,
        actions=batch["actions"],
        next_obs=batch["next_obs"],
        next_actions=actions,
    )
    assert current_q.shape == next_q.shape == (3, 2)
    with pytest.raises(NotImplementedError):
        model(forward_type=ForwardType.DEFAULT, obs=obs)


@pytest.mark.parametrize("algorithm_name", ["ac", "td3"])
@pytest.mark.parametrize("critic_head", ["multi_q_mlp", "cross_q_mlp"])
def test_prefix_losses_use_fsdp_forward(tmp_path, algorithm_name, critic_head):
    import torch.distributed as dist
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    from rlinf.models.embodiment.base_policy import ForwardType
    from rlinf.models.embodiment.modules.batch_renorm import BatchRenorm

    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("CPU FSDP coverage requires the Gloo distributed backend")
    if dist.is_initialized():
        pytest.skip("CPU FSDP coverage requires an isolated process group")
    dist.init_process_group(
        "gloo", init_method=(tmp_path / "store").as_uri(), rank=0, world_size=1
    )
    try:
        algorithm, context, batch = _make_prefix_training_case(
            algorithm_name, critic_head
        )
        raw_model = context.model
        context.model = FSDP(
            raw_model, device_id=torch.device("cpu"), use_orig_params=True
        )
        context.target_model = FSDP(
            context.target_model, device_id=torch.device("cpu"), use_orig_params=True
        )
        online_calls = []
        target_calls = []
        critic_outputs = []

        def record_online(module, args, kwargs, output):
            online_calls.append(kwargs["forward_type"])
            if kwargs["forward_type"] == ForwardType.SAC_Q:
                output = (output, None)
            if kwargs["forward_type"] in (ForwardType.SAC_Q, ForwardType.CROSSQ_Q):
                for q in output:
                    if q is not None and q.requires_grad:
                        q.retain_grad()
                critic_outputs.append(output)

        def record_target(module, args, kwargs, output):
            target_calls.append(kwargs["forward_type"])
            if kwargs["forward_type"] == ForwardType.SAC:
                assert kwargs["deterministic"] is True
                assert kwargs["apply_action_noise"] is False

        context.model.register_forward_hook(record_online, with_kwargs=True)
        context.target_model.register_forward_hook(record_target, with_kwargs=True)
        renorms = [m for m in raw_model.modules() if isinstance(m, BatchRenorm)]
        critic_type = ForwardType.CROSSQ_Q if renorms else ForwardType.SAC_Q
        critic_loss, _ = algorithm.critic_loss(context, batch)
        actor_calls = [ForwardType.SAC] if algorithm_name == "ac" else []
        assert online_calls == actor_calls + [critic_type]
        assert target_calls == (
            [ForwardType.SAC] if algorithm_name == "td3" else []
        ) + ([] if renorms else [ForwardType.SAC_Q])
        assert all(m.steps.item() == 1 for m in renorms)
        current_q, next_q = critic_outputs[0]
        if renorms:
            assert next_q is not None and next_q.requires_grad
            reward_target = batch["rewards"][:, :1] + 0.9 * batch["rewards"][:, 1:2]
            not_done = ~batch["dones"].any(dim=-1, keepdim=True)
            target = (
                reward_target
                + not_done * 0.9**2 * next_q.detach().min(dim=-1, keepdim=True).values
            )
            torch.testing.assert_close(
                critic_loss, (current_q - target).square().mean()
            )
        critic_loss.backward()
        assert current_q.grad is not None
        assert next_q is None or next_q.grad is None
        assert all(
            p.grad is None or torch.count_nonzero(p.grad) == 0
            for p in raw_model.actor_head.parameters()
        )
        assert all(p.grad is None for p in context.target_model.parameters())
        assert all(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in raw_model.q_head.parameters()
        )
        context.model.zero_grad(set_to_none=True)
        actor_loss, entropy, metrics = algorithm.actor_loss(context, batch)
        assert torch.isfinite(actor_loss) and torch.isfinite(entropy)
        assert online_calls[-2:] == [ForwardType.SAC, critic_type]
        assert metrics["bc_weight"] == pytest.approx(0.6)
        assert metrics["q_weight"] == pytest.approx(0.5)
        actor_loss.backward()
        # A second microbatch must not let accumulated critic gradients change clipping.
        second_loss, _, _ = algorithm.actor_loss(context, batch)
        second_loss.backward()
        from rlinf.workers.actor.fsdp_prefix_off_policy_worker import (
            PrefixOffPolicyRuntime,
        )

        actor_params = list(raw_model.actor_head.parameters())
        expected_norm = torch.stack([p.grad.norm() for p in actor_params]).norm()
        assert all(p.grad is not None for p in raw_model.q_head.parameters())
        for p in raw_model.q_head.parameters():
            p.grad.mul_(1000)
        optimizer = torch.optim.SGD(actor_params, lr=0.01)
        worker = object.__new__(PrefixOffPolicyRuntime)
        worker.model = context.model
        norm = worker.clip_optimizer_grad_norm(optimizer, max_norm=0.01)
        torch.testing.assert_close(norm, expected_norm)
        assert all(p.grad is None for p in raw_model.q_head.parameters())
        assert torch.stack([p.grad.norm() for p in actor_params]).norm() <= 0.01001
        assert all(m.steps.item() == 1 for m in renorms)

        from rlinf.scheduler.hardware.accelerators.accelerator import AcceleratorType
        from rlinf.workers.actor.fsdp_prefix_off_policy_worker import (
            PrefixOffPolicyFSDPPolicy,
        )

        worker = object.__new__(PrefixOffPolicyFSDPPolicy)
        worker.cfg = context.cfg
        from rlinf.data.schema.embodied_trajectory import RolloutGeometry
        from rlinf.envs.layout import EnvLayout

        worker._rollout_geometry = RolloutGeometry(
            layout=EnvLayout(OmegaConf.create({}), 1, "env.train"),
            stage_num=1,
            num_action_chunks=2,
            actor_world_size=1,
        )
        worker.cfg.actor.global_batch_size = worker.cfg.actor.micro_batch_size = 3
        worker.cfg.actor.optim = worker.cfg.actor.critic_optim = {"clip_grad": 10.0}
        worker.cfg.algorithm.critic_actor_ratio = 2
        worker.cfg.algorithm.target_update_freq = 2 if algorithm_name == "td3" else 1
        worker.cfg.algorithm.tau = 0.5
        worker.algorithm_component = algorithm
        worker.model, worker.target_model = context.model, context.target_model
        worker.device = torch.device("cpu")
        worker.torch_dtype = torch.float32
        worker._world_size = worker.gradient_accumulation = 1
        worker._accelerator_type = AcceleratorType.NO_ACCEL
        worker._timer_metrics = {}
        worker.enable_drq = False
        worker.target_model_initialized = True
        worker.target_update_type = "all"
        worker.critic_actor_ratio = 2
        worker.alpha_optimizer = None
        from rlinf.models.embodiment.modules.entropy_tunning import EntropyTemperature

        worker.entropy_temp = EntropyTemperature(0.0, alpha_type="fixed_alpha")
        worker.optimizer = torch.optim.SGD(raw_model.actor_head.parameters(), lr=0.01)
        worker.qf_optimizer = torch.optim.SGD(raw_model.q_head.parameters(), lr=0.01)
        worker.lr_scheduler = torch.optim.lr_scheduler.ConstantLR(
            worker.optimizer, factor=1.0
        )
        worker.qf_lr_scheduler = torch.optim.lr_scheduler.ConstantLR(
            worker.qf_optimizer, factor=1.0
        )
        worker.buffer_dataloader_iter = iter([batch] * 6)
        for step, train_actor in enumerate([True, True, True, False, True, True]):
            worker.update_step = step
            actor_before = [
                p.detach().clone() for p in raw_model.actor_head.parameters()
            ]
            target_before = [
                p.detach().clone() for p in worker.target_model.parameters()
            ]
            metrics = worker.update_one_epoch(train_actor=train_actor)
            if algorithm_name == "td3":
                update_actor = train_actor and (step + 1) % 2 == 0
                update_targets = update_actor
            else:
                update_actor = train_actor and step % 2 == 0
                update_targets = True
            assert ("sac/actor_loss" in metrics) == update_actor
            assert (
                any(
                    not torch.equal(before, after)
                    for before, after in zip(
                        actor_before, raw_model.actor_head.parameters()
                    )
                )
                == update_actor
            )
            for before, online, target in zip(
                target_before,
                worker.model.parameters(),
                worker.target_model.parameters(),
            ):
                expected = (before + online.detach()) / 2 if update_targets else before
                torch.testing.assert_close(target, expected, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "algorithm_name,actor_head,expected_distribution",
    [
        ("ac", "deterministic_mlp", "stochastic"),
        ("td3", "fixed_std_mlp", "deterministic"),
    ],
)
def test_prefix_algorithms_enforce_declared_actor_capabilities(
    algorithm_name, actor_head, expected_distribution
):
    _, context, _ = _make_prefix_training_case(algorithm_name, "multi_q_mlp")
    context.cfg.actor.model.actor_head.name = actor_head
    with pytest.raises(ValueError, match=f"requires a {expected_distribution} actor"):
        build_prefix_off_policy_algorithm(context.cfg)


@pytest.mark.parametrize(
    "algorithm_name,key,value,match",
    [
        ("td3", "algorithm.entropy_tuning.alpha_type", "softplus", "fixed_alpha"),
        ("ac", "algorithm.entropy_tuning", None, "fixed_alpha"),
        ("td3", "algorithm.actor_agg_q", "max", "actor_agg_q"),
        ("ac", "algorithm.actor_agg_q", "min", "actor_agg_q"),
        ("td3", "algorithm.agg_q", "mean", "agg_q='min'"),
        ("td3", "algorithm.target_policy_noise", -0.1, "target_policy_noise"),
        ("td3", "algorithm.target_noise_clip", float("inf"), "target_noise_clip"),
        ("td3", "algorithm.critic_actor_ratio", 0, "positive integer"),
        ("td3", "algorithm.target_update_freq", 1, "target_update_freq"),
        ("td3", "algorithm.target_update_type", "q_head_only", "target_update_type"),
    ],
)
def test_prefix_algorithms_reject_unsupported_config_at_build(
    algorithm_name, key, value, match
):
    _, context, _ = _make_prefix_training_case(algorithm_name, "multi_q_mlp")
    OmegaConf.update(context.cfg, key, value)
    with pytest.raises(ValueError, match=match):
        build_prefix_off_policy_algorithm(context.cfg)


def _compose_prefix_config(monkeypatch, config_dir, config_name):
    from hydra import compose, initialize_config_dir

    root = Path(__file__).resolve().parents[2]
    monkeypatch.setenv("EMBODIED_PATH", str(root / "examples/embodiment"))
    monkeypatch.setenv("REPO_PATH", str(root))
    with initialize_config_dir(config_dir=str(root / config_dir), version_base="1.1"):
        return compose(config_name=config_name)


@pytest.mark.parametrize(
    "config_dir,config_name,feature_path,expected_pool,expected_image_only",
    [
        (
            "examples/embodiment/config",
            "maniskill_prefix_stage2_td3_mlp_steam",
            "rollout.prefix_feature_model",
            "masked_mean",
            True,
        ),
        *[
            (
                "examples/embodiment/config",
                name,
                "rollout.prefix_feature_model",
                "rlt_token",
                False,
            )
            for name in (
                "maniskill_rlt_stage2_ac_mlp",
                "maniskill_rlt_stage2_td3_mlp",
            )
        ],
        *[
            (config_dir, name, "actor.model", "rlt_token", False)
            for config_dir, name in (
                ("examples/sft/config", "maniskill_rlt_stage1_sft_openpi_pi05"),
                ("tests/e2e_tests/sft", "maniskill_rlt_stage1_sft_openpi_pi05"),
            )
        ],
        (
            "tests/e2e_tests/embodied",
            "maniskill_rlt_stage2_ac_mlp",
            "rollout.prefix_feature_model",
            "rlt_token",
            False,
        ),
    ],
)
def test_prefix_configs_resolve_pool_from_prefix_block(
    monkeypatch,
    config_dir,
    config_name,
    feature_path,
    expected_pool,
    expected_image_only,
):
    from rlinf.models.embodiment.openpi.rlt_config import build_rlt_config

    cfg = _compose_prefix_config(monkeypatch, config_dir, config_name)
    OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    model_cfg = OmegaConf.select(cfg, feature_path)
    rlt_cfg = build_rlt_config(model_cfg.openpi, parent_cfg=model_cfg)
    assert rlt_cfg.prefix_pool == expected_pool
    assert rlt_cfg.prefix_image_only is expected_image_only


@pytest.mark.parametrize(
    "config_name",
    [
        "maniskill_prefix_stage2_td3_mlp_steam",
        "maniskill_prefix_stage2_td3_mlp_steam_calibration",
    ],
)
def test_steam_presets_use_each_checkpoint_for_normalization(monkeypatch, config_name):
    from rlinf.algorithms.expert import build_expert_model_config

    cfg = _compose_prefix_config(monkeypatch, "examples/embodiment/config", config_name)
    OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    feature_cfg = cfg.rollout.prefix_feature_model
    assert feature_cfg.openpi_data.norm_stats_path is None
    assert feature_cfg.openpi_data.repo_id == "maniskill_peginsertionside_joint"
    if cfg.rollout.expert_model is not None:
        expert_cfg = build_expert_model_config(
            cfg, cfg.rollout.model, rlt_feature_model_config=feature_cfg
        )
        assert expert_cfg.openpi_data.norm_stats_path is None
        assert expert_cfg.openpi_data.repo_id == feature_cfg.openpi_data.repo_id
        assert Path(expert_cfg.model_path).name == "actor"
    checkpoint_root = Path("/path/to/maniskill_rlt_stage1_sft_openpi_pi05/checkpoints")
    assert Path(feature_cfg.model_path) == (checkpoint_root / "global_step_1000/actor")
    if cfg.rollout.expert_model is not None:
        assert Path(expert_cfg.model_path) == checkpoint_root / "global_step_3000/actor"
    assert cfg.rollout.routing_gate.model.model_path == (
        "/path/to/rlt_steam_value_model_sft/checkpoints/global_step_5000/actor"
    )
    assert feature_cfg.prefix.pool == "masked_mean"
    assert feature_cfg.prefix.image_only is True


def test_steam_calibration_preset_collects_without_a_phase_head(monkeypatch):
    from rlinf.algorithms.rlt.rlt_steam_critical_phase_gate import SteamRoutingGate

    cfg = _compose_prefix_config(
        monkeypatch,
        "examples/embodiment/config",
        "maniskill_prefix_stage2_td3_mlp_steam_calibration",
    )
    gate = SteamRoutingGate(_FakeSteamCritic(), cfg.rollout.routing_gate)
    assert gate.phase_head is None
    assert not gate.controls_actor_routing
    assert gate.emit_phase_features
    assert gate.expert_mode == "shadow"
    assert cfg.rollout.expert_model is None
    assert cfg.rollout.rollout_backend == "huggingface"
    assert cfg.runner.max_steps == 20
    assert cfg.runner.val_check_interval == cfg.runner.save_interval == -1
    assert cfg.algorithm.rlt_gate_calibration.enable
    assert (
        cfg.algorithm.rlt_gate_calibration.save_path
        == f"{cfg.runner.logger.log_path}/{cfg.runner.logger.experiment_name}/gate_calibration"
    )
    assert cfg.algorithm.rlt_schedule.warmup_post_collect_updates == 3000
    for mode in ("train", "eval"):
        switch = cfg.env[mode].rlt_policy_switch
        assert switch.routing_source == "environment"
        assert not switch.expert_takeover.enable
        assert switch.expert_takeover.oracle_metrics.enable

    training_cfg = _compose_prefix_config(
        monkeypatch,
        "examples/embodiment/config",
        "maniskill_prefix_stage2_td3_mlp_steam",
    )
    assert training_cfg.rollout.routing_gate.actor_switch.enable
    assert training_cfg.algorithm.rlt_schedule.warmup_min_size == 1000
    assert training_cfg.algorithm.rlt_schedule.warmup_post_collect_updates == 3000
    assert training_cfg.runner.val_check_interval == 25
    assert training_cfg.runner.save_interval == 500
    assert training_cfg.rollout.routing_gate.actor_switch.phase_head_path == (
        "/path/to/steam_phase_head.pt"
    )
    assert training_cfg.rollout.routing_gate.actor_switch.enter_threshold is None
    assert training_cfg.rollout.routing_gate.actor_switch.patience_chunks is None
    expert = training_cfg.rollout.routing_gate.expert_takeover
    assert expert.mode == "shadow"
    assert expert.enter_threshold is None
    assert expert.patience_chunks is None
    assert expert.warmup_chunks is None
    assert training_cfg.env.train.rlt_policy_switch.routing_source == "rollout"
    assert not training_cfg.algorithm.rlt_gate_calibration.enable


def test_prefix_off_policy_loss_requires_prefix_obs_contract():
    from rlinf.config import ObsContract, SupportedModel, get_model_obs_contract

    assert get_model_obs_contract(SupportedModel.PREFIX_POLICY) == ObsContract.PREFIX
    for model_type in (SupportedModel.MLP_POLICY, SupportedModel.OPENPI):
        assert get_model_obs_contract(model_type) == ObsContract.STATE


def test_prefix_e2e_config_builds_current_policy_and_algorithm(monkeypatch):
    from rlinf.models.embodiment.base_policy import ForwardType

    cfg = _compose_prefix_config(
        monkeypatch, "tests/e2e_tests/embodied", "maniskill_rlt_stage2_ac_mlp"
    )
    assert cfg.algorithm.loss_type == "prefix_off_policy"
    assert cfg.algorithm.name == "ac"
    assert cfg.actor.model.model_type == cfg.rollout.model.model_type == "prefix_policy"
    algorithm = build_prefix_off_policy_algorithm(cfg)
    model = get_model(cfg.actor.model)
    rollout_model = get_model(cfg.rollout.model)
    rollout_model.load_state_dict(model.state_dict())
    obs = {
        "z_rl": torch.zeros(2, 2048),
        "proprio": torch.zeros(2, 9),
        "ref_chunk": torch.zeros(2, 10, 8),
    }
    actions = algorithm.target_actions(SimpleNamespace(model=model), obs)
    assert actions.shape == (2, 80)
    q_values = model(forward_type=ForwardType.SAC_Q, obs=obs, actions=actions)
    assert q_values.shape == (2, 2)
    assert cfg.runner.max_epochs == 1
    assert cfg.env.train.total_num_envs == 8
    assert cfg.rollout.prefix_feature_model.model_path == (
        "/workspace/dataset/RLinf-Maniskill-RLT-Stage1/"
    )


@pytest.mark.parametrize(
    "legacy_key", ["stage2_z_source", "prefix_pool", "rlt_image_only"]
)
def test_build_rlt_config_rejects_openpi_pooling_fields(legacy_key):
    from rlinf.models.embodiment.openpi.rlt_config import build_rlt_config

    model_cfg = OmegaConf.create(
        {"prefix": {}, "openpi": {"use_rlt": True, legacy_key: False}}
    )
    with pytest.raises(ValueError, match=f"openpi.{legacy_key} is no longer"):
        build_rlt_config(model_cfg.openpi, parent_cfg=model_cfg)


def test_prefix_feature_width_must_match_policy_z_dim():
    from rlinf.models.embodiment.prefix_features import (
        check_prefix_feature_dim,
        extract_prefix_obs,
    )

    class FeatureModel:
        z_dim = 4

        def __init__(self, width):
            self.width = width

        def extract_prefix_obs(self, env_obs):
            return {
                "z_rl": torch.zeros(2, self.width),
                "proprio": torch.zeros(2, 3),
                "ref_chunk": torch.zeros(2, 2, 2),
            }

    assert extract_prefix_obs(FeatureModel(4), {})["z_rl"].shape == (2, 4)
    with pytest.raises(ValueError, match="last dimension 5, expected z_dim=4"):
        extract_prefix_obs(FeatureModel(5), {})
    check_prefix_feature_dim(FeatureModel(4), 4)
    with pytest.raises(ValueError, match="width 4, but actor.model.z_dim is 6"):
        check_prefix_feature_dim(FeatureModel(4), 6)


class _FakeSteamImageProcessor:
    def __init__(self, image_keys):
        self.image_keys = image_keys

    def __call__(self, images, image_masks, return_tensors, train):
        del return_tensors, train
        return {
            "pixel_values": {
                key: value.permute(0, 3, 1, 2).float() for key, value in images.items()
            },
            "image_masks": image_masks,
        }


class _FakeSteamCritic(torch.nn.Module):
    """Checkpoint stand-in whose score is the mean pixel change of a pair."""

    def __init__(self, image_keys=("image",)):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1))
        self.prediction_batch_sizes = []
        self.config = SimpleNamespace(
            max_token_len=4,
            num_bins=2,
            fusion_hidden_dim=2,
            num_frames_per_pair=2,
            ensemble_size=1,
        )
        self.processor = SimpleNamespace(
            image_processor=_FakeSteamImageProcessor(list(image_keys)),
            process_text=lambda prompts, max_length, return_tensors: {
                "input_ids": torch.zeros(len(prompts), max_length, dtype=torch.long),
                "attention_mask": torch.ones(len(prompts), max_length),
            },
        )

    def predict(self, observation):
        pair = observation["images"]["image"]
        self.prediction_batch_sizes.append(pair.shape[0])
        score = (pair[:, 1] - pair[:, 0]).mean(dim=(1, 2, 3))
        return SimpleNamespace(
            predicted_values=score,
            hidden_states=score[:, None].repeat(1, 6) + 1.0,
        )


def _steam_gate_cfg(**overrides):
    cfg = {
        "chunk_size": 1,
        "lookback_chunks": 1,
        "actor_switch": {"enable": False, "collect_phase_features": True},
        "expert_takeover": {
            "enable": True,
            "warmup_chunks": 1,
            "patience_chunks": 1,
            "enter_threshold": 0.0,
        },
    }
    cfg.update(overrides)
    return OmegaConf.create(cfg)


def test_steam_gate_emits_phase_features_only_for_ready_rows():
    from rlinf.algorithms.rlt.rlt_steam_critical_phase_gate import SteamRoutingGate

    gate = SteamRoutingGate(_FakeSteamCritic(), _steam_gate_cfg())

    def step(pixel_values, reset_mask=None):
        images = torch.tensor(pixel_values, dtype=torch.uint8)[:, None, None, None]
        return gate.step(
            {
                "main_images": images.expand(-1, 2, 2, 3),
                "task_descriptions": ["insert", "insert"],
            },
            mode="train",
            stage_id=0,
            reset_mask=reset_mask,
            external_actor_switch=torch.ones(2, dtype=torch.bool),
        )

    first = step([10, 10])
    assert gate.model.prediction_batch_sizes == []
    assert not first.diagnostics["rlt_gate_score_ready"].any()
    assert torch.count_nonzero(first.phase_features) == 0

    second = step([30, 50])
    assert gate.model.prediction_batch_sizes == [2]
    assert second.diagnostics["rlt_gate_score_ready"].all()
    torch.testing.assert_close(
        second.diagnostics["rlt_gate_score_min"][:, 0], torch.tensor([20.0, 40.0])
    )
    assert torch.count_nonzero(second.phase_features) == second.phase_features.numel()

    third = step([60, 10], reset_mask=torch.tensor([False, True]))
    assert gate.model.prediction_batch_sizes == [2, 1]
    assert third.diagnostics["rlt_gate_score_ready"][:, 0].tolist() == [True, False]
    torch.testing.assert_close(
        third.diagnostics["rlt_gate_score_min"][:, 0], torch.tensor([30.0, 0.0])
    )
    torch.testing.assert_close(
        third.phase_features[0], torch.full((1, 6), 31.0, dtype=torch.float16)
    )
    assert torch.count_nonzero(third.phase_features[1]) == 0


def test_steam_gate_maps_processor_cameras_to_env_observations():
    from rlinf.algorithms.rlt.rlt_steam_critical_phase_gate import SteamRoutingGate

    gate = SteamRoutingGate(
        _FakeSteamCritic(), _steam_gate_cfg(cameras={"image": "rgb"})
    )
    env_obs = {
        "rgb": torch.zeros(1, 2, 2, 3, dtype=torch.uint8),
        "task_descriptions": ["insert"],
    }
    decision = gate.step(env_obs, mode="eval", stage_id=0)
    assert decision.phase_features.shape == (1, 1, 6)
    with pytest.raises(KeyError, match="'image' to env observation 'rgb'"):
        gate.step(
            {"task_descriptions": ["insert"], "main_images": env_obs["rgb"]},
            mode="eval",
            stage_id=1,
        )
    with pytest.raises(ValueError, match="missing \\['wrist_image'\\]"):
        SteamRoutingGate(
            _FakeSteamCritic(("image", "wrist_image")),
            _steam_gate_cfg(cameras={"image": "rgb"}),
        )
    with pytest.raises(ValueError, match="routing_gate.main_image_key"):
        SteamRoutingGate(_FakeSteamCritic(), _steam_gate_cfg(main_image_key="image"))


def _gr00t_npu_patch_modules():
    from rlinf.models.embodiment.gr00t.gr00t_n1d5 import npu_patches as n1d5
    from rlinf.models.embodiment.gr00t.gr00t_n1d6 import npu_patches as n1d6
    from rlinf.models.embodiment.gr00t.gr00t_n1d7 import npu_patches as n1d7

    return {"n1d5": n1d5, "n1d6": n1d6, "n1d7": n1d7}


def test_gr00t_npu_patches_are_inert_off_ascend(monkeypatch):
    # Every GR00T version registers its Ascend patches through the same pair of
    # calls, and off NPU both do nothing, so a CUDA run is untouched.
    from rlinf.scheduler import AcceleratorType
    from rlinf.utils.patcher import Patcher

    monkeypatch.setattr(Worker, "accelerator_type", AcceleratorType.NO_ACCEL)
    for version, module in _gr00t_npu_patch_modules().items():
        Patcher.clear()
        state = module.apply_npu_patches(Patcher)
        assert state is None, version
        module.restore_npu_patches(Patcher, state)
        assert Patcher._mappings_dict == {}, version


def test_gr00t_npu_fused_kernel_paths_resolve_for_every_version():
    # The Patcher names replacements by string path, so a moved or renamed
    # kernel wrapper has to fail here rather than at model construction on NPU.
    from rlinf.utils.patcher import Patcher

    for path in (
        "rlinf.models.embodiment.gr00t.npu_common.npu_rmsnorm_forward",
        "rlinf.models.embodiment.gr00t.npu_common.npu_apply_rotary_pos_emb",
        "rlinf.models.embodiment.gr00t.gr00t_n1d5.npu_patches.npu_rmsnorm_forward",
        "rlinf.models.embodiment.gr00t.gr00t_n1d5.npu_patches.npu_apply_rotary_pos_emb",
    ):
        _, obj = Patcher._get_parent_obj_and_obj(path)
        assert callable(obj), path


def test_npu_flash_attention_binding_fills_only_missing_names(monkeypatch):
    # GR00T's vendored SigLIP2 attention leaves its flash-attention names
    # undefined on Ascend; binding supplies them without displacing a module
    # that found real kernels.
    from rlinf.models.embodiment.gr00t import npu_common

    def fake_symbols():
        return {"flash_attn_varlen_func": "npu", "_flash_supports_window_size": False}

    monkeypatch.setattr(npu_common, "_npu_flash_attention_symbols", fake_symbols)

    vendored = ModuleType("modeling_siglip2")
    npu_common.bind_npu_flash_attention(vendored)
    assert vendored.flash_attn_varlen_func == "npu"
    assert vendored._flash_supports_window_size is False

    with_real_kernels = ModuleType("modeling_siglip2")
    with_real_kernels.flash_attn_varlen_func = "cuda"
    npu_common.bind_npu_flash_attention(with_real_kernels)
    assert with_real_kernels.flash_attn_varlen_func == "cuda"


def test_npu_flash_attention_binding_reaches_a_later_import(monkeypatch, tmp_path):
    # The vendored module is loaded by trust_remote_code after the patches are
    # registered, so the binding has to apply as it is imported, and stop once
    # the installer's uninstall callable runs.
    from rlinf.models.embodiment.gr00t import npu_common

    monkeypatch.setattr(
        npu_common, "_npu_flash_attention_symbols", lambda: {"flash_attn_func": "npu"}
    )
    (tmp_path / "modeling_siglip2.py").write_text("flash_attn_func = None\n")
    monkeypatch.syspath_prepend(str(tmp_path))

    stop = npu_common.install_npu_flash_attention("modeling_siglip2")
    try:
        sys.modules.pop("modeling_siglip2", None)
        import modeling_siglip2

        assert modeling_siglip2.flash_attn_func == "npu"
    finally:
        stop()
        sys.modules.pop("modeling_siglip2", None)

    import modeling_siglip2 as unbound

    assert unbound.flash_attn_func is None


def test_npu_flash_attention_cache_is_inert_off_ascend(monkeypatch):
    from rlinf.models.embodiment.gr00t.npu_common import (
        install_npu_flash_attention_cache,
    )
    from rlinf.scheduler import AcceleratorType

    monkeypatch.setattr(Worker, "accelerator_type", AcceleratorType.NO_ACCEL)
    assert not install_npu_flash_attention_cache()


@pytest.mark.parametrize("padded", [False, True])
def test_npu_flash_attention_cache_preserves_gradients_and_mask_updates(
    monkeypatch, padded
):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU required")
    from transformers import modeling_flash_attention_utils as flash_utils
    from transformers.integrations import npu_flash_attention as native_flash
    from transformers.models.qwen3 import Qwen3Config, Qwen3Model

    if hasattr(native_flash, "get_attn_mask_npu"):
        pytest.skip("Legacy Transformers NPU FlashAttention required")
    from rlinf.models.embodiment.gr00t.npu_common import (
        install_npu_flash_attention_cache,
    )
    from rlinf.scheduler import AcceleratorType

    monkeypatch.setattr(Worker, "accelerator_type", AcceleratorType.NPU)
    monkeypatch.setattr(
        flash_utils, "flash_attn_func", native_flash.npu_flash_attn_func
    )
    monkeypatch.setattr(
        flash_utils, "flash_attn_varlen_func", native_flash.npu_flash_attn_varlen_func
    )
    original = (
        flash_utils._get_unpad_data,
        flash_utils.flash_attn_func,
        flash_utils.flash_attn_varlen_func,
    )
    for name, value in zip(
        ("_get_unpad_data", "flash_attn_func", "flash_attn_varlen_func"), original
    ):
        monkeypatch.setattr(flash_utils, name, value)
    assert install_npu_flash_attention_cache()
    assert install_npu_flash_attention_cache()
    cached = (
        flash_utils._get_unpad_data,
        flash_utils.flash_attn_func,
        flash_utils.flash_attn_varlen_func,
    )
    torch.manual_seed(1234)
    config = Qwen3Config(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    config._attn_implementation = "flash_attention_2"
    model = Qwen3Model(config).to(device="npu", dtype=torch.bfloat16).eval()
    ids = torch.randint(1, 128, (2, 32), device="npu")
    mask = torch.ones_like(ids)
    if padded:
        mask[1, :4] = 0
        mask[0, -2:] = 0
    upstream = torch.randn(2, 32, 128, device="npu") / (2 * 32 * 128)
    for updated in (False, True):
        if updated:
            mask[1, :4] = 1 - mask[1, :4]
            with torch.no_grad():
                model.layers[0].self_attn.q_proj.weight.add_(0.001)
        outputs, gradients = [], []
        for functions in (original, cached):
            for name, value in zip(
                ("_get_unpad_data", "flash_attn_func", "flash_attn_varlen_func"),
                functions,
            ):
                setattr(flash_utils, name, value)
            model.zero_grad(set_to_none=True)
            output = model(input_ids=ids, attention_mask=mask, use_cache=False)
            (output.last_hidden_state.float() * upstream).sum().backward()
            outputs.append(output.last_hidden_state.detach().clone())
            gradients.append(
                {
                    name: parameter.grad.detach().clone()
                    for name, parameter in model.named_parameters()
                    if parameter.grad is not None
                }
            )
        torch.testing.assert_close(outputs[1], outputs[0], rtol=0, atol=0)
        assert gradients[0].keys() == gradients[1].keys() and gradients[0]
        for name, expected in gradients[0].items():
            torch.testing.assert_close(gradients[1][name], expected, rtol=0, atol=0)


def test_openpi_kernels_compile_only_where_inductor_can_run(monkeypatch):
    # OpenPI's fused kernels go through Inductor, which needs Triton. Ascend and
    # MUSA venvs have none, and compiling there used to fail at the first
    # forward, so absence of Triton has to read as "do not compile".
    from rlinf.models.embodiment.openpi.modules import utils

    real_find_spec = importlib.util.find_spec

    def without_triton(name, *args, **kwargs):
        return None if name == "triton" else real_find_spec(name, *args, **kwargs)

    utils.inductor_available.cache_clear()
    monkeypatch.setattr(importlib.util, "find_spec", without_triton)
    try:
        assert utils.inductor_available() is False
    finally:
        utils.inductor_available.cache_clear()

    # An explicit choice still wins over the platform default, in both directions.
    utils.set_torch_compile(True)
    assert utils.torch_compile_enabled() is True
    utils.set_torch_compile(False)
    assert utils.torch_compile_enabled() is False


def test_npu_sdpa_context_materializes_a_broadcast_mask():
    # Ascend's attention kernel rejects a mask whose query dimension is 1, which
    # CUDA broadcasts. GR00T's DiT builds exactly that, so the context has to
    # expand it to the query length and leave every other mask alone.
    from rlinf.models.embodiment.gr00t import npu_common

    seen = {}

    def record(query, key, value, attn_mask=None, *args, **kwargs):
        seen["mask_shape"] = None if attn_mask is None else tuple(attn_mask.shape)
        return torch.zeros_like(query)

    original = torch.nn.functional.scaled_dot_product_attention
    torch.nn.functional.scaled_dot_product_attention = record
    try:
        q = torch.zeros(2, 32, 51, 64)
        kv = torch.zeros(2, 32, 570, 64)
        with npu_common.npu_sdpa_context():
            torch.nn.functional.scaled_dot_product_attention(
                q, kv, kv, attn_mask=torch.zeros(2, 32, 1, 570)
            )
            assert seen["mask_shape"] == (2, 32, 51, 570)

            # A mask that already spans the queries is passed through untouched.
            torch.nn.functional.scaled_dot_product_attention(
                q, kv, kv, attn_mask=torch.zeros(2, 32, 51, 570)
            )
            assert seen["mask_shape"] == (2, 32, 51, 570)

            torch.nn.functional.scaled_dot_product_attention(q, kv, kv)
            assert seen["mask_shape"] is None
        # The context restores what it replaced.
        assert torch.nn.functional.scaled_dot_product_attention is record
    finally:
        torch.nn.functional.scaled_dot_product_attention = original


@pytest.mark.parametrize(
    ("batch", "frames", "channel", "grid_h", "grid_w", "patch", "merge", "t_p"),
    [
        (2, 2, 3, 4, 4, 14, 2, 2),
        (1, 4, 3, 8, 6, 14, 2, 2),
        (3, 1, 3, 2, 2, 16, 1, 1),
        (2, 2, 3, 6, 4, 7, 2, 1),
    ],
)
def test_qwen_patchify_matches_upstream_10d_layout(
    batch, frames, channel, grid_h, grid_w, patch, merge, t_p
):
    """The staged <=8-dim packing reproduces the upstream 10-dim chain."""
    from rlinf.models.embodiment.qwen_vl.npu_patchify import _patchify_qwen_vl

    torch.manual_seed(0)
    height, width = grid_h * patch, grid_w * patch
    patches = torch.randn(batch, frames, channel, height, width)
    grid_t = frames // t_p

    upstream = patches.view(
        batch,
        grid_t,
        t_p,
        channel,
        grid_h // merge,
        merge,
        patch,
        grid_w // merge,
        merge,
        patch,
    )
    upstream = upstream.permute(0, 1, 4, 7, 5, 8, 3, 2, 6, 9)
    upstream = upstream.reshape(
        batch, grid_t * grid_h * grid_w, channel * t_p * patch * patch
    )

    staged = _patchify_qwen_vl(patches, patch, t_p, merge)
    assert staged.shape == upstream.shape
    torch.testing.assert_close(staged, upstream)


def test_gr00t_n1d6_batched_eagle_processor_aligns_frames_to_patch_factor(monkeypatch):
    from PIL import Image

    class FakeCollator:
        pass

    class FakeProcessor:
        pass

    processing_mod = ModuleType("gr00t.model.gr00t_n1d6.processing_gr00t_n1d6")
    processing_mod.Gr00tN1d6DataCollator = FakeCollator
    processing_mod.Gr00tN1d6Processor = FakeProcessor
    for name in ("gr00t", "gr00t.model", "gr00t.model.gr00t_n1d6"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setitem(sys.modules, processing_mod.__name__, processing_mod)

    mod_name = "rlinf.models.embodiment.gr00t.gr00t_n1d6.device_transform"
    monkeypatch.delitem(sys.modules, mod_name, raising=False)
    device_transform = importlib.import_module(mod_name)

    proc = FakeProcessor()
    proc.collator = FakeCollator()
    proc.processor = SimpleNamespace(
        pixels_per_token=784,
        apply_chat_template=lambda conv, **kw: f"prompt:{len(conv[0]['content'])}",
    )
    device_transform.BatchedEagleProcessor.upgrade(proc)
    proc.set_device("cpu")

    # 256x256 is not divisible by sqrt(784)=28 (or SigLIP2 patch_size=14);
    # smart_resize rounds it to 252x252 (9*28 = 18*14) matching PIL resize.
    raw_256 = np.arange(2 * 3 * 256 * 256, dtype=np.uint8).reshape(2, 3, 256, 256)
    out_256 = proc._apply_vlm_processing(raw_256, "pick up bowl")["vlm_content"]
    assert out_256["text"] == "prompt:3"
    assert len(out_256["images"]) == 2
    expected_0 = np.transpose(
        np.asarray(
            Image.fromarray(np.transpose(raw_256[0], (1, 2, 0))).resize((252, 252))
        ),
        (2, 0, 1),
    )
    assert out_256["images"][0].shape == (3, 252, 252)
    torch.testing.assert_close(out_256["images"][0], torch.from_numpy(expected_0))

    # 224x224 is already a multiple of 28 and passes through without resizing.
    raw_224 = np.zeros((1, 3, 224, 224), dtype=np.uint8)
    out_224 = proc._apply_vlm_processing(raw_224, "pick up bowl")["vlm_content"]
    assert out_224["images"][0].shape == (3, 224, 224)


def test_cosmos3_sglang_training_returns_nft_endpoints_without_logprobs():
    from safetensors.torch import save

    from rlinf.models.embodiment.cosmos3.cosmos3_action_model import shifted_timesteps
    from rlinf.models.embodiment.cosmos3.sglang_adapter import Cosmos3SGLangAdapter

    cfg = _cosmos3_sglang_cfg(batching_max_size=2)
    cfg.rollout.model.update(
        num_action_chunks=2, num_frames=3, num_inference_steps=4, size="32x32"
    )
    adapter = Cosmos3SGLangAdapter(cfg, rank=0)
    obs = {
        "main_images": torch.zeros(2, 32, 32, 3, dtype=torch.uint8),
        "task_descriptions": ["pick the bowl", "pick the bowl"],
    }
    payload, state = adapter.encode_request(obs, mode="train")
    assert payload["rollout_return_step_indices"] == [4]

    def tensor(value):
        return {"__tensor__": True, "data": save({"t": value})}

    times = shifted_timesteps(4, 10.0, torch.device("cpu"))
    raw_actions = torch.zeros(2, 2, 10)
    raw_actions[:, :, 3] = 1.0
    raw_actions[:, :, 7] = 1.0
    raw_actions[0, :, 9] = -0.5
    raw_actions[1, :, 9] = 0.5
    endpoints = torch.arange(56, dtype=torch.float32).reshape(2, 28)
    response = [
        {
            "generated_output": tensor(raw_actions[i]),
            "dit_trajectory": {
                "timesteps": tensor(times[-1:] * 1000),
                "sigmas": tensor(times),
                "latents": tensor(endpoints[i : i + 1]),
            },
        }
        for i in range(2)
    ]

    actions, info = adapter.decode_response(response, state, mode="train")
    assert actions.shape == (2, 2, 7)
    torch.testing.assert_close(actions[:, :, 6], raw_actions[:, :, 9])
    inputs = info["forward_inputs"]
    torch.testing.assert_close(inputs["nft_x0"], raw_actions)
    torch.testing.assert_close(inputs["nft_joint_x0"], endpoints)
    assert inputs["nft_joint_noise"].shape == endpoints.shape
    assert torch.isfinite(inputs["nft_joint_noise"]).all()
    assert info["prev_logprobs"].shape == (2, 2, 7)
    assert not info["prev_logprobs"].any()
    assert info["prev_values"] is None
    assert not {"latent", "next_latent", "step"}.intersection(inputs)


def test_psi0_rtc_prefix_survives_the_last_denoise_step():
    from rlinf.models.embodiment.psi0.psi0_sampler import (
        Psi0StochasticTransitionSampler,
    )

    class Scheduler:
        def set_timesteps(self, num_inference_steps, device=None):
            self.sigmas = torch.linspace(1.0, 0.0, num_inference_steps + 1)
            self.timesteps = self.sigmas[:-1] * 1000

    torch.manual_seed(0)
    batch_size, horizon, action_dim, overlap = 1, 30, 4, 6
    condition_actions = torch.zeros(batch_size, horizon, action_dim)
    condition_actions[:, :overlap] = torch.randn(batch_size, overlap, action_dim)
    condition_mask = torch.zeros(batch_size, horizon, dtype=torch.bool)
    condition_mask[:, :overlap] = True

    plan, transition = Psi0StochasticTransitionSampler().sample(
        scheduler=Scheduler(),
        num_inference_steps=10,
        initial_noise=torch.randn(batch_size, horizon, action_dim),
        # A non-zero velocity on the prefix would move it on every Euler step.
        velocity_fn=lambda samples, timestep: torch.ones_like(samples),
        condition_actions=condition_actions,
        condition_mask=condition_mask,
        generator=torch.Generator().manual_seed(1),
    )

    assert torch.equal(plan[:, :overlap], condition_actions[:, :overlap])
    assert not transition.sample_mask[:, :overlap].any()
    assert torch.all(transition.logprobs[:, :overlap] == 0)


@pytest.mark.parametrize("step", [0, 4, 9])
def test_lingbotvlav2_sde_has_finite_first_and_last_step_density(step):
    from rlinf.models.embodiment.lingbotvlav2.utils import (
        flow_sde_transition,
        gaussian_logprob,
    )

    x = torch.zeros(2, 50, 55)
    velocity = torch.ones_like(x, requires_grad=True)
    times = torch.linspace(1, 0, 11)
    time, delta = times[step], times[step] - times[step + 1]
    mean, std = flow_sde_transition(x, velocity, time, delta, 0.3)
    assert torch.isfinite(mean).all() and std > 0
    sample = (mean + std).detach()
    score = gaussian_logprob(sample, mean, std)
    expected = -0.5 - std.log() - 0.5 * np.log(2 * np.pi)
    torch.testing.assert_close(
        score, torch.full_like(score, expected), atol=1e-5, rtol=0
    )
    score.sum().backward()
    assert torch.isfinite(velocity.grad).all()


def test_lingbotvlav2_zero_noise_recovers_flow_ode():
    from rlinf.models.embodiment.lingbotvlav2.utils import (
        flow_sde_transition,
    )

    x, velocity = torch.randn(2, 50, 55), torch.randn(2, 50, 55)
    mean, std = flow_sde_transition(
        x, velocity, torch.tensor(0.5), torch.tensor(0.1), 0
    )
    torch.testing.assert_close(mean, x - 0.1 * velocity)
    assert std == 0


def test_lingbotvlav2_replay_reproduces_the_sampled_sde_step():
    from rlinf.models.embodiment.lingbotvlav2.utils import (
        sample_with_one_sde_step,
        score_sde_step,
    )

    weight = torch.nn.Parameter(torch.tensor(0.5))

    def velocity_fn(x, time):
        return weight * x + time.view(-1, 1, 1)

    torch.manual_seed(0)
    times = torch.linspace(1, 0, 11)
    noise = torch.randn(3, 50, 55)
    sde_steps = torch.tensor([0, 4, 9])
    with torch.no_grad():
        _, states, logprobs = sample_with_one_sde_step(
            noise, velocity_fn, times, 0.3, sde_steps
        )
        # The ODE over the first nine steps reaches the last step's input.
        before_last, _, _ = sample_with_one_sde_step(
            noise, velocity_fn, times[:10], 0.3, None
        )
    torch.testing.assert_close(states[0, 0], noise[0], rtol=0, atol=0)
    torch.testing.assert_close(states[2, 0], before_last[2], rtol=0, atol=0)

    replay = score_sde_step(states, velocity_fn, times, sde_steps, 0.3)
    torch.testing.assert_close(replay, logprobs, rtol=0, atol=0)
    replay.sum().backward()
    assert weight.grad is not None and torch.isfinite(weight.grad)


def test_lingbotvlav2_eval_noise_is_independent_of_global_rng_and_advances():
    from rlinf.models.embodiment.lingbotvlav2.utils import EvalNoiseSampler

    first, second = EvalNoiseSampler(7), EvalNoiseSampler(7)
    shape, device = (2, 50, 55), torch.device("cpu")
    initial = first.sample(shape, device)
    torch.randn(1000)
    torch.testing.assert_close(initial, second.sample(shape, device), rtol=0, atol=0)
    following = first.sample(shape, device)
    assert not torch.equal(initial, following)
    torch.testing.assert_close(following, second.sample(shape, device), rtol=0, atol=0)
    assert not torch.equal(initial, EvalNoiseSampler(8).sample(shape, device))


def test_lingbotvlav2_rl_trains_the_action_expert_but_not_its_routers():
    from rlinf.models.embodiment.lingbotvlav2.utils import is_rl_trainable

    layer = "model.qwenvl_with_expert.qwen_expert.model.layers.3.mlp"
    assert not is_rl_trainable(f"{layer}.gate.weight")
    assert is_rl_trainable(f"{layer}.experts.gate_proj")
    assert is_rl_trainable(f"{layer}.shared_expert.gate_proj.weight")
    assert is_rl_trainable("model.action_out_proj.weight")
    assert not is_rl_trainable(
        "model.qwenvl_with_expert.qwenvl.model.layers.0.mlp.gate_proj.weight"
    )


def test_lingbotvlav2_sft_mode_keeps_backbone_in_train_mode():
    from rlinf.models.embodiment.lingbotvlav2.lingbotvlav2_action_model import (
        LingbotVLAV2ActionModel,
    )
    from rlinf.models.embodiment.lingbotvlav2.lingbotvlav2_sft_model import (
        LingbotVLAV2SftModel,
    )

    class Policy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.qwenvl_with_expert = torch.nn.Module()
            self.model.qwenvl_with_expert.qwenvl = torch.nn.Linear(2, 2)

    sft_model = LingbotVLAV2SftModel.__new__(LingbotVLAV2SftModel)
    torch.nn.Module.__init__(sft_model)
    sft_model.vla_model = Policy()
    sft_model.train()

    rl_model = LingbotVLAV2ActionModel.__new__(LingbotVLAV2ActionModel)
    torch.nn.Module.__init__(rl_model)
    rl_model.vla_model = Policy()
    rl_model.train()

    assert sft_model.vla_model.model.qwenvl_with_expert.qwenvl.training
    assert not rl_model.vla_model.model.qwenvl_with_expert.qwenvl.training
    assert not hasattr(rl_model, "apply_fsdp2")
    assert not hasattr(rl_model, "register_optimizer_hooks")


def test_lingbotvlav2_sft_forward_preserves_batch_inputs():
    from rlinf.models.embodiment.lingbotvlav2.lingbotvlav2_sft_model import (
        LingbotVLAV2SftModel,
    )

    class CapturingPolicy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Linear(1, 1)
            self.received = None

        def forward(self, **kwargs):
            self.received = kwargs
            scalar = torch.tensor(1.0)
            loss_dict = {
                "router_z_loss": torch.tensor(0.1),
                "moe_summary/entropy_avg_rank0": torch.tensor(0.5),
                "batch_mean_losses": torch.tensor([1.0, 2.0]),
                "extra_detail": torch.tensor(0.25),
            }
            return scalar, scalar, scalar, scalar, scalar, scalar, loss_dict, None

    adapter = LingbotVLAV2SftModel.__new__(LingbotVLAV2SftModel)
    torch.nn.Module.__init__(adapter)
    policy = CapturingPolicy()
    adapter.vla_model = policy
    adapter.sft_teachers = None
    adapter.log_detailed_sft_metrics = False
    joint_mask = torch.tensor([[[True, False], [True, True]]])
    action_is_pad = torch.tensor([[False, True]])
    noise = torch.randn(1, 2, 2)
    time = torch.tensor([0.25])
    data = {
        "images": torch.randn(1, 1, 3, 2, 2),
        "img_masks": torch.ones(1, 1, dtype=torch.bool),
        "state": torch.randn(1, 2),
        "lang_tokens": torch.ones(1, 2, dtype=torch.long),
        "lang_masks": torch.ones(1, 2, dtype=torch.bool),
        "actions": torch.randn(1, 2, 2),
        "joint_mask": joint_mask,
        "action_is_pad": action_is_pad,
        "noise": noise,
        "time": time,
        "depth_targets": torch.randn(1, 3, 2),
        "future_depth_targets": torch.randn(1, 3, 2),
        "future_video_targets": torch.randn(1, 3, 2),
        "future_video_current_patch": torch.randn(1, 3, 2),
    }
    original_joint_mask = joint_mask.clone()
    original_noise = noise.clone()
    original_time = time.clone()

    output = adapter.sft_forward(data)

    assert torch.equal(policy.received["joint_mask"], original_joint_mask)
    assert torch.equal(policy.received["action_is_pad"], action_is_pad)
    assert torch.equal(policy.received["noise"], original_noise)
    assert torch.equal(policy.received["time"], original_time)
    assert torch.equal(data["joint_mask"], original_joint_mask)
    assert policy.received["state"].dtype == data["state"].dtype
    for key in (
        "depth_targets",
        "future_depth_targets",
        "future_video_targets",
        "future_video_current_patch",
    ):
        torch.testing.assert_close(policy.received[key], data[key], rtol=0, atol=0)
    assert "router_z_loss" in output
    assert "moe_summary/entropy_avg" in output
    assert "moe_summary/entropy_avg_rank0" not in output
    assert "batch_mean_losses" not in output
    assert "extra_detail" not in output

    adapter.log_detailed_sft_metrics = True
    detailed = adapter.sft_forward(data)
    assert "extra_detail" in detailed
    assert "batch_mean_losses" not in detailed


def test_lingbotvlav2_read_checkpoint_metadata(monkeypatch, tmp_path):
    from rlinf.models.embodiment.lingbotvlav2.utils import read_checkpoint_metadata

    complete_dir = tmp_path / "complete"
    complete_dir.mkdir()
    expected_complete = {
        "max_action_dim": 55,
        "chunk_size": 50,
        "source": "checkpoint",
    }
    (complete_dir / "config.json").write_text(json.dumps(expected_complete))
    invalid_yaml = tmp_path / "invalid.yaml"
    invalid_yaml.write_text("invalid: [")
    assert (
        read_checkpoint_metadata(complete_dir, invalid_yaml, action_chunk_size=32)
        == expected_complete
    )

    foundation_dir = tmp_path / "foundation"
    foundation_dir.mkdir()
    (foundation_dir / "config.json").write_text(json.dumps({"model_type": "qwen3_vl"}))
    training_config_path = tmp_path / "lingbotvla_cli.yaml"
    training_config_path.write_text(
        "model:\n"
        "  max_action_dim: 55\n"
        "  max_state_dim: 55\n"
        "  chunk_size: 32\n"
        "train:\n"
        "  chunk_size: 50\n"
        "  router_z_loss_coeff: 1e-4\n"
    )
    assert read_checkpoint_metadata(
        foundation_dir, training_config_path, action_chunk_size=50
    ) == {
        "max_action_dim": 55,
        "max_state_dim": 55,
        "chunk_size": 50,
        "router_z_loss_coeff": 0.0001,
        "align_params": {},
    }

    no_chunk_cfg = tmp_path / "no_chunk.yaml"
    no_chunk_cfg.write_text(
        json.dumps(
            {
                "model": {"config_key": "LingbotVLAV2Config"},
                "train": {"max_action_dim": 55, "max_state_dim": 55},
            }
        )
    )
    metadata = read_checkpoint_metadata(
        foundation_dir, no_chunk_cfg, action_chunk_size=50
    )
    assert metadata["max_action_dim"] == 55
    assert metadata["max_state_dim"] == 55
    assert metadata["chunk_size"] == 50

    missing_state_cfg = tmp_path / "missing_state.yaml"
    missing_state_cfg.write_text(
        json.dumps({"model": {}, "train": {"max_action_dim": 55}})
    )
    with pytest.raises(ValueError, match="max_state_dim"):
        read_checkpoint_metadata(
            foundation_dir, missing_state_cfg, action_chunk_size=50
        )

    if importlib.util.find_spec("lingbotvla") is not None:
        monkeypatch.setattr(
            torch.cuda, "get_device_capability", lambda device=None: (8, 0)
        )
        monkeypatch.setattr(
            torch.cuda, "get_device_name", lambda device=None: "CPU test"
        )
        cli_ckpt_dir = tmp_path / "run" / "checkpoints" / "global_step_0" / "hf_ckpt"
        cli_ckpt_dir.mkdir(parents=True)
        (cli_ckpt_dir / "config.json").write_text(
            json.dumps({"model_type": "qwen3_vl"})
        )
        (tmp_path / "run" / "lingbotvla_cli.yaml").write_text(
            json.dumps(
                {
                    "model": {"max_action_dim": 55, "max_state_dim": 55},
                    "train": {"chunk_size": 50},
                }
            )
        )
        assert read_checkpoint_metadata(
            cli_ckpt_dir, invalid_yaml, action_chunk_size=50
        ) == {"max_action_dim": 55, "max_state_dim": 55, "chunk_size": 50}


def test_lingbotvlav2_sft_config_validation(monkeypatch):
    from hydra import compose, initialize_config_dir

    from rlinf.config import validate_fsdp_cfg, validate_sft_cfg

    root = Path(__file__).resolve().parents[2]
    monkeypatch.setenv("EMBODIED_PATH", str(root / "examples/sft"))

    with initialize_config_dir(
        config_dir=str(root / "examples/sft/config"), version_base="1.1"
    ):
        cfg = compose(config_name="robotwin_sft_lingbotvlav2")
    OmegaConf.resolve(cfg)
    assert not cfg.actor.model.get("is_sft", False)
    for unused_key in (
        "num_steps",
        "noise_level",
        "forward_micro_batch_size",
        "add_value_head",
        "enable_alignment_heads",
    ):
        assert unused_key not in cfg.actor.model
    for unused_path in ("robot_config_path", "stats_path"):
        assert unused_path not in cfg.actor.model.lingbotvlav2
    assert cfg.data.train_data_paths == "/path/to/robotwin_train.txt"
    assert cfg.actor.model.model_path == "/path/to/lingbot-vla-v2-6b"
    assert cfg.actor.model.tokenizer_path == "/path/to/Qwen3-VL-4B-Instruct"
    assert cfg.actor.model.precision == "fp32"
    assert cfg.actor.model.action_dim == 14
    assert cfg.actor.model.lingbotvlav2.config_path == "/path/to/lingbot-vla-v2"
    assert cfg.actor.model.lingbotvlav2.training_config_path == "/path/to/robotwin.yaml"
    validate_sft_cfg(cfg)
    validate_fsdp_cfg(cfg.actor)

    assert cfg.actor.model.is_sft is True
    assert "enable_alignment_heads" not in cfg.actor.model
    assert cfg.actor.optim.optimizer == "muon"
    assert cfg.actor.optim.lr_scheduler == "cosine"
    assert cfg.actor.optim.muon_include_3d_params is True

    alias_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    alias_cfg.actor.model.precision = "32"
    alias_cfg.actor.fsdp_config.strategy = "FSDP2"
    alias_cfg.actor.fsdp_config.sharding_strategy = "full-shard"
    alias_cfg.actor.fsdp_config.amp_autocast = None
    alias_cfg.actor.fsdp_config.mixed_precision = None
    alias_cfg.actor.fsdp_config.grad_scaler = None
    validate_sft_cfg(alias_cfg)

    eval_only_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    eval_only_cfg.data.train_data_paths = None
    eval_only_cfg.data.val_data_paths = "/tmp/val.txt"
    with pytest.raises(ValueError, match="train_data_paths"):
        validate_sft_cfg(eval_only_cfg)

    invalid_cases = [
        ("actor.model.lingbotvlav2.config_path", "", "config_path"),
        ("actor.model.is_lora", True, "is_lora"),
        ("actor.model.precision", "bf16", "precision=fp32"),
        ("data.val_data_paths", "/tmp/val.txt", "val_data_paths"),
        ("actor.enable_offload", True, "enable_offload"),
        ("actor.fsdp_config.strategy", "fsdp", "strategy=fsdp2"),
        ("actor.fsdp_config.sharding_strategy", "hybrid_shard", "full_shard"),
        (
            "actor.fsdp_config.gradient_checkpointing",
            True,
            "train.enable_gradient_checkpointing",
        ),
        ("actor.fsdp_config.cpu_offload", True, "cpu_offload"),
        ("actor.fsdp_config.amp_autocast.enabled", True, "amp_autocast"),
        ("actor.fsdp_config.grad_scaler.enabled", True, "grad_scaler"),
        ("actor.fsdp_config.mixed_precision.param_dtype", "bf16", "param_dtype=null"),
    ]
    for dotted_key, bad_value, match in invalid_cases:
        bad_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
        OmegaConf.update(bad_cfg, dotted_key, bad_value)
        with pytest.raises(ValueError, match=match):
            validate_sft_cfg(bad_cfg)


@pytest.mark.parametrize("future_images", [{}, {"future_pil_images": None}])
def test_lingbotvlav2_sft_rejects_missing_future_images(future_images):
    from rlinf.models.embodiment.lingbotvlav2.lingbotvlav2_sft_model import (
        AlignmentTeachers,
    )

    teachers = object.__new__(AlignmentTeachers)
    teachers.align_params = {"depth": None, "use_future_video": True}
    batch = {"pil_images": torch.ones(1), **future_images}

    with pytest.raises(ValueError, match="requires future_pil_images"):
        teachers.add_targets(batch, torch.device("cpu"), "cpu")


@pytest.mark.parametrize("sharded", [False, True])
def test_lingbotvlav2_load_vla_checkpoint_handles_disabled_alignment_heads(
    tmp_path, sharded
):
    from safetensors.torch import save_file
    from torch import nn

    from rlinf.models.embodiment.lingbotvlav2.utils import load_vla_checkpoint

    class FakePolicy(nn.Module):
        def __init__(self, with_alignment: bool):
            super().__init__()
            self.model = nn.Module()
            self.model.proj = nn.Linear(2, 2, bias=False)
            if with_alignment:
                self.model.depth_align_embs = nn.Parameter(torch.empty(3, 2))

    tensors = {
        "model.proj.weight": torch.ones(2, 2),
        "model.depth_align_embs": torch.ones(3, 2),
    }
    if sharded:
        shard_name = "model-00001-of-00001.safetensors"
        save_file(tensors, str(tmp_path / shard_name))
        (tmp_path / "model.safetensors.index.json").write_text(
            json.dumps(
                {
                    "metadata": {
                        "total_size": sum(t.numel() * 4 for t in tensors.values())
                    },
                    "weight_map": dict.fromkeys(tensors, shard_name),
                }
            ),
            encoding="utf-8",
        )
    else:
        save_file(tensors, str(tmp_path / "model.safetensors"))
    model = FakePolicy(with_alignment=False)

    def disabled_alignment_keys():
        full_policy = FakePolicy(with_alignment=True)
        return (set(full_policy.state_dict()) - set(model.state_dict())) | {
            "model.future_video_head.weight"
        }

    load_vla_checkpoint(
        model,
        tmp_path,
        strict=False,
        allowed_extra_keys_fn=disabled_alignment_keys,
    )
    assert torch.equal(model.model.proj.weight, torch.ones(2, 2))

    with pytest.raises(RuntimeError):
        load_vla_checkpoint(
            model,
            tmp_path,
            strict=True,
            allowed_extra_keys_fn=lambda: pytest.fail("provider must not run"),
        )

    if sharded:
        return
    save_file(
        {
            "model.proj.weight": torch.ones(2, 2),
            "model.unexpected.weight": torch.ones(1),
        },
        str(tmp_path / "model.safetensors"),
    )
    with pytest.raises(RuntimeError, match="disabled alignment heads"):
        load_vla_checkpoint(
            model,
            tmp_path,
            strict=False,
            allowed_extra_keys_fn=disabled_alignment_keys,
        )


def _lingbotvlav2_ppo_cfg(overrides: dict):
    """The PPO settings LingBot-VLA V2 accepts, with dotted-key overrides."""
    cfg = OmegaConf.create(
        {
            "runner": {"task_type": "embodied", "only_eval": False},
            "actor": {
                "model": {"model_type": "lingbotvlav2", "precision": "fp32"},
                "fsdp_config": {
                    "strategy": "fsdp2",
                    "mixed_precision": {
                        "param_dtype": "bf16",
                        "cast_forward_inputs": False,
                    },
                },
            },
            "rollout": {"model": {"precision": "bf16"}},
            "algorithm": {"logprob_type": "token_level", "reward_type": "chunk_level"},
        }
    )
    for key, value in overrides.items():
        OmegaConf.update(cfg, key, value)
    return cfg


@pytest.mark.parametrize(
    "key,value,message",
    [
        ("algorithm.reward_type", "action_level", "reward_type=chunk_level"),
        ("actor.fsdp_config.strategy", "fsdp", "strategy=fsdp2"),
        ("actor.model.precision", "bf16", "actor.model.precision=fp32"),
        ("actor.fsdp_config.mixed_precision.param_dtype", "fp32", "param_dtype=bf16"),
        (
            "actor.fsdp_config.mixed_precision.cast_forward_inputs",
            True,
            "cast_forward_inputs",
        ),
        ("rollout.model.precision", "fp32", "rollout.model.precision=bf16"),
        ("actor.model.is_sft", True, "is_sft=false"),
    ],
)
def test_lingbotvlav2_rejects_unsupported_ppo_settings(key, value, message):
    from rlinf.config import validate_embodied_cfg

    with pytest.raises(ValueError, match=message):
        validate_embodied_cfg(_lingbotvlav2_ppo_cfg({key: value}))


def test_lingbotvlav2_treats_a_missing_cast_forward_inputs_as_the_fsdp_default():
    from rlinf.config import validate_embodied_cfg

    cfg = _lingbotvlav2_ppo_cfg({})
    del cfg.actor.fsdp_config.mixed_precision["cast_forward_inputs"]
    with pytest.raises(ValueError, match="cast_forward_inputs"):
        validate_embodied_cfg(cfg)


def test_lingbotvlav2_eval_rejects_fp32_rollout_weights():
    from rlinf.config import validate_embodied_cfg

    cfg = OmegaConf.create(
        {
            "runner": {"task_type": "embodied_eval", "only_eval": True},
            "rollout": {
                "model": {
                    "model_type": "lingbotvlav2",
                    "num_action_chunks": 50,
                    "precision": "fp32",
                }
            },
        }
    )
    with pytest.raises(ValueError, match="rollout.model.precision=bf16"):
        validate_embodied_cfg(cfg)


def test_lingbotvlav2_smoke_config_composes(monkeypatch):
    from hydra import compose, initialize_config_dir

    root = Path(__file__).resolve().parents[2]
    monkeypatch.setenv("REPO_PATH", str(root))
    monkeypatch.setenv("ROBOTWIN_ASSETS_PATH", "/explicit/asset")
    monkeypatch.setenv("LINGBOT_VLA_V2_PATH", "/explicit/lingbot-vla-v2")
    with initialize_config_dir(
        config_dir=str(root / "tests/e2e_tests/embodied"), version_base="1.1"
    ):
        cfg = compose(config_name="robotwin_ppo_lingbotvlav2")
    OmegaConf.resolve(cfg)
    assert dict(cfg.cluster.component_placement) == {"actor, env, rollout": "0-1"}
    assert cfg.actor.model.model_type == "lingbotvlav2"
    assert cfg.actor.model.lingbotvlav2.attention_implementation == "eager"
    rollout_model_cfg = OmegaConf.merge(cfg.actor.model, cfg.rollout.model)
    assert rollout_model_cfg.lingbotvlav2.attention_implementation == "eager"
    assert cfg.actor.model.action_dim == 14
    assert cfg.actor.model.num_action_chunks == 50
    assert cfg.actor.model.precision == "fp32" and cfg.rollout.model.precision == "bf16"
    assert not cfg.actor.fsdp_config.mixed_precision.cast_forward_inputs
    assert cfg.actor.model.lingbotvlav2.stats_path.startswith(
        "/explicit/lingbot-vla-v2/"
    )
    assert cfg.algorithm.adv_type == "gae" and cfg.algorithm.loss_type == "actor_critic"
    assert cfg.runner.max_steps == 1 and cfg.env.train.total_num_envs == 4


class _PrefixFeatureModel:
    z_dim = 8

    def extract_prefix_obs(self, env_obs):
        batch = env_obs["states"].shape[0]
        return {
            "z_rl": torch.ones(batch, self.z_dim),
            "proprio": env_obs["states"].to(dtype=torch.float32),
            "ref_chunk": torch.zeros(batch, 4, 7),
        }


@pytest.mark.parametrize("trailing_dim", [False, True])
def test_pool_prefix_masked_mean(trailing_dim):
    hidden = torch.tensor(
        [
            [[1.0, 0.0], [3.0, 0.0], [9.0, 0.0]],
            [[2.0, 0.0], [4.0, 0.0], [8.0, 0.0]],
        ]
    )
    mask = torch.tensor([[True, True, False], [True, False, False]])
    pooled = pool_prefix(
        hidden, mask[..., None] if trailing_dim else mask, mode="masked_mean"
    )
    torch.testing.assert_close(pooled[0], torch.tensor([2.0, 0.0]))
    torch.testing.assert_close(pooled[1], torch.tensor([2.0, 0.0]))


@pytest.mark.parametrize(
    "mask,expected_indices",
    [
        ([[True, True, False, False], [True, True, True, False]], [1, 2]),
        ([[True, False, True, False], [False, True, False, True]], [2, 3]),
        ([[False, False, False, False], [True, False, False, False]], [0, 0]),
    ],
)
@pytest.mark.parametrize("trailing_dim", [False, True])
def test_pool_prefix_mean_and_last(mask, expected_indices, trailing_dim):
    hidden = torch.arange(24, dtype=torch.float32).reshape(2, 4, 3)
    mean = pool_prefix(hidden, None, mode="mean")
    torch.testing.assert_close(mean, hidden.mean(dim=1))
    last = pool_prefix(hidden, None, mode="last")
    torch.testing.assert_close(last, hidden[:, -1])
    mask = torch.tensor(mask)
    last_valid = pool_prefix(
        hidden, mask[..., None] if trailing_dim else mask, mode="last"
    )
    torch.testing.assert_close(last_valid, hidden[torch.arange(2), expected_indices])


def test_prefix_feature_model_protocol_and_policy():
    from rlinf.models.embodiment.base_policy import ForwardType

    feature = _PrefixFeatureModel()
    assert isinstance(feature, PrefixFeatureModel)
    obs = extract_prefix_obs(feature, {"states": torch.zeros(2, 3)})
    assert tuple(obs.keys()) == PREFIX_OBS_KEYS
    policy = PrefixPolicy(
        prefix_dim=feature.z_dim,
        proprio_dim=3,
        action_dim=7,
        num_action_chunks=4,
        ref_num_action_chunks=4,
        actor_head_cfg={"name": "fixed_std_mlp", "hidden_dims": [8, 8]},
        critic_head_cfg={"name": "multi_q_mlp", "hidden_dims": [8, 8]},
    )
    action, _, _ = policy(forward_type=ForwardType.SAC, obs=obs)
    assert action.shape == (2, 28)


@pytest.mark.parametrize("algorithm_name", ["ac", "td3"])
@pytest.mark.parametrize("probability", [0.0, 0.3])
def test_prefix_actor_reference_dropout_only_enabled_for_positive_probability(
    algorithm_name, probability
):
    from rlinf.models.embodiment.base_policy import ForwardType

    _, context, batch = _make_prefix_training_case(algorithm_name, "multi_q_mlp")
    context.cfg.algorithm.reference_dropout_prob = probability
    algorithm = build_prefix_off_policy_algorithm(context.cfg)
    actor_requests = []

    def record_request(module, args, kwargs):
        if kwargs["forward_type"] == ForwardType.SAC:
            actor_requests.append(kwargs)

    handle = context.model.register_forward_pre_hook(record_request, with_kwargs=True)
    try:
        loss, _, _ = algorithm.actor_loss(context, batch)
    finally:
        handle.remove()
    assert torch.isfinite(loss)
    assert len(actor_requests) == 1
    assert actor_requests[0]["apply_reference_dropout"] is (probability > 0.0)
    assert actor_requests[0]["reference_dropout_prob"] == probability


def test_prefix_runtime_synchronizes_through_worker_platform(monkeypatch):
    from rlinf.workers.actor.fsdp_prefix_off_policy_worker import PrefixOffPolicyRuntime

    platform = MagicMock(spec=["synchronize", "empty_cache"])
    barrier = MagicMock()
    monkeypatch.setattr(torch.distributed, "barrier", barrier)
    runtime = PrefixOffPolicyRuntime()
    runtime.torch_platform = platform
    runtime._synchronize_after_training()
    platform.synchronize.assert_called_once_with()
    barrier.assert_called_once_with()
    platform.empty_cache.assert_called_once_with()


@pytest.mark.parametrize(
    "use_rlt,pool,expected",
    [(False, None, "masked_mean"), (True, None, "rlt_token"), (True, "last", "last")],
)
def test_prefix_pool_selection_and_parent_configuration(use_rlt, pool, expected):
    from rlinf.models.embodiment.openpi.rlt_config import build_rlt_config

    model_cfg = OmegaConf.create(
        {"openpi": {"use_rlt": use_rlt}, "prefix": {"pool": pool, "image_only": False}}
    )
    rlt_cfg = build_rlt_config(model_cfg.openpi, parent_cfg=model_cfg)
    assert rlt_cfg.prefix_pool == expected
    assert rlt_cfg.prefix_image_only is False


@pytest.mark.parametrize("algorithm_name", ["ac", "td3"])
def test_prefix_zero_reference_dropout_preserves_actor_outputs_and_rng(algorithm_name):
    from rlinf.models.embodiment.base_policy import ForwardType

    _, context, batch = _make_prefix_training_case(algorithm_name, "multi_q_mlp")
    rng_state = torch.get_rng_state()
    with_dropout = context.model(
        forward_type=ForwardType.SAC,
        obs=batch["curr_obs"],
        apply_reference_dropout=True,
        reference_dropout_prob=0.0,
    )
    rng_after_dropout = torch.get_rng_state()
    torch.set_rng_state(rng_state)
    without_dropout = context.model(
        forward_type=ForwardType.SAC,
        obs=batch["curr_obs"],
        apply_reference_dropout=False,
        reference_dropout_prob=0.0,
    )
    from rlinf.models.embodiment.base_policy import ForwardType

    torch.testing.assert_close(with_dropout, without_dropout, rtol=0, atol=0)
    assert torch.equal(torch.get_rng_state(), rng_after_dropout)


@pytest.mark.parametrize(
    "noise_sigma,noise_clip", [(0.2, 0.5), (1.0, 0.2), (0.0, 0.5), (0.2, 0.0)]
)
def test_prefix_td3_target_policy_smoothing(noise_sigma, noise_clip):
    from rlinf.models.embodiment.base_policy import ForwardType

    algorithm, context, batch = _make_prefix_training_case("td3", "multi_q_mlp")
    context.cfg.algorithm.target_policy_noise = noise_sigma
    context.cfg.algorithm.target_noise_clip = noise_clip
    algorithm = build_prefix_off_policy_algorithm(context.cfg)
    with torch.no_grad():
        for parameter in context.target_model.actor_head.parameters():
            parameter.zero_()
        linears = [
            module
            for module in context.target_model.actor_head.mlp.modules()
            if isinstance(module, torch.nn.Linear)
        ]
        linears[-1].bias.copy_(torch.tensor([-0.95, 0.0, 0.0, 0.95]))
        actions, _, _ = context.target_model(
            forward_type=ForwardType.SAC,
            obs=batch["next_obs"],
            deterministic=True,
            apply_action_noise=False,
        )
    torch.manual_seed(0)
    rng_state = torch.get_rng_state().clone()
    if noise_sigma > 0 and noise_clip > 0:
        noise = (torch.randn_like(actions) * noise_sigma).clamp(-noise_clip, noise_clip)
        expected = (actions + noise).clamp(-1, 1)
        if noise_sigma > noise_clip:
            assert (noise.abs() == noise_clip).any()
        assert (expected.abs() == 1).any()
    else:
        expected = actions
    torch.set_rng_state(rng_state)
    actual = algorithm.target_actions(context, batch["next_obs"])
    torch.testing.assert_close(actual, expected)
    if noise_sigma == 0 or noise_clip == 0:
        assert torch.equal(torch.get_rng_state(), rng_state)


@pytest.mark.parametrize("sample_actions", [True, False])
def test_prefix_td3_actor_uses_q1_with_optional_rlt_sampling(sample_actions):
    from rlinf.models.embodiment.base_policy import ForwardType

    algorithm, context, batch = _make_prefix_training_case("td3", "multi_q_mlp")
    context.cfg.algorithm.reference_dropout_prob = 0.0
    if not sample_actions:
        context.cfg.algorithm.actor_update_action_noise = False
    context.cfg.algorithm.actor_weight_schedule.enable = False
    context.cfg.algorithm.bc_weight = 0.0
    context.cfg.algorithm.q_weight = 1.0
    rng_state = torch.get_rng_state().clone()
    loss, _, _ = algorithm.actor_loss(context, batch)
    rng_after_loss = torch.get_rng_state().clone()
    torch.set_rng_state(rng_state)
    actions, _, _ = context.model(
        forward_type=ForwardType.SAC,
        obs=batch["curr_obs"],
        apply_action_noise=sample_actions,
        apply_reference_dropout=False,
    )
    q_values = context.model(
        forward_type=ForwardType.SAC_Q, obs=batch["curr_obs"], actions=actions
    )
    torch.testing.assert_close(loss, -q_values[..., 0].mean())
    assert torch.equal(torch.get_rng_state(), rng_after_loss)
    assert torch.equal(rng_after_loss, rng_state) is (not sample_actions)


@pytest.mark.parametrize("raw", [-1.2, 1.2])
def test_prefix_td3_exploration_adds_noise_before_clamping(raw):
    from rlinf.models.embodiment.mlp_policy.heads import DeterministicMLPActor

    actor = DeterministicMLPActor(1, 1, 1, {"hidden_dims": [], "noise_sigma": 0.5})
    linear = next(m for m in actor.mlp.modules() if isinstance(m, torch.nn.Linear))
    with torch.no_grad():
        linear.weight.zero_()
        linear.bias.fill_(raw)
    state = torch.zeros(32, 1)
    torch.manual_seed(0)
    noise = torch.randn_like(state) * 0.5
    torch.manual_seed(0)
    actual, _ = actor(
        state,
        state,
        deterministic=False,
        apply_reference_dropout=False,
        reference_dropout_prob=0,
        apply_action_noise=True,
    )
    torch.testing.assert_close(actual, (raw + noise).clamp(-1, 1))
    actual.sum().backward()
    expected_grad = ((raw + noise).abs() < 1).sum().float().reshape(1)
    torch.testing.assert_close(linear.bias.grad, expected_grad)


@pytest.mark.parametrize(
    "negative_limit,boundary,has_phase,expected_negative",
    [
        (4, 4, True, [16, 17, 18, 19]),
        (2, 4, True, [18, 19]),
        (8, 4, True, [0, 5, 10, 15, 16, 17, 18, 19]),
        (4, 0, True, [0, 6, 13, 19]),
        (0, 4, True, list(range(20))),
        (4, 4, False, [0, 8, 15, 23]),
        (0, 4, False, list(range(24))),
    ],
)
def test_steam_calibration_training_samples_respect_negative_budget(
    tmp_path, negative_limit, boundary, has_phase, expected_negative
):
    from rlinf.algorithms.rlt.rlt_steam_phase_head import RLT_PHASE_FEATURE_KEY
    from toolkits.rlt.calibrate_steam_gates import EpisodeRef, build_training_tensors

    trace_path = tmp_path / "trace_0.pt"
    zeros = torch.zeros(24, 1)
    geometry = torch.arange(24)[:, None] >= (20 if has_phase else 24)
    torch.save(
        {
            RLT_PHASE_FEATURE_KEY: torch.arange(24).reshape(24, 1, 1, 1).float(),
            "rlt_gate_score_min": zeros,
            "rlt_gate_score_ready": torch.ones(24, 1, dtype=torch.bool),
            "rlt_gate_actor_active": zeros.bool(),
            "geometry_critical_active": geometry,
            "rlt_oracle_expert_active": zeros.bool(),
            "reward_sum": zeros,
        },
        trace_path,
    )
    ref = EpisodeRef("episode", trace_path, 0, 0, 24, 10, None)
    features, labels = build_training_tensors(
        [ref],
        positive_window_chunks=4,
        max_negative_chunks=negative_limit,
        boundary_negative_chunks=boundary,
    )
    expected_indices = expected_negative + (list(range(20, 24)) if has_phase else [])
    torch.testing.assert_close(
        features.flatten(), torch.tensor(expected_indices, dtype=features.dtype)
    )
    torch.testing.assert_close(labels, geometry[expected_indices, 0].float())


def test_steam_gate_uses_head_metadata_and_warns_on_overrides(tmp_path, caplog):
    from rlinf.algorithms.rlt.rlt_steam_critical_phase_gate import SteamRoutingGate
    from rlinf.algorithms.rlt.rlt_steam_phase_head import SteamPhaseHead

    path = tmp_path / "head.pt"
    head = SteamPhaseHead(input_dim=6, hidden_dim=2)
    for threshold in (0.7, 0.9):
        head.save_checkpoint(
            path,
            metadata={
                "recommended_enter_threshold": threshold,
                "recommended_patience_chunks": 4,
                "recommended_expert_gate": {
                    "enter_threshold": -0.3,
                    "patience_chunks": 6,
                    "warmup_chunks": 2,
                },
            },
        )
        cfg = _steam_gate_cfg(
            actor_switch={
                "enable": True,
                "phase_head_path": str(path),
                "enter_threshold": None,
                "patience_chunks": None,
            },
            expert_takeover={
                "enable": True,
                "mode": "shadow",
                "enter_threshold": None,
                "patience_chunks": None,
                "warmup_chunks": None,
            },
        )
        gate = SteamRoutingGate(_FakeSteamCritic(), cfg)
        assert gate.enter_threshold == threshold
        assert gate.patience_chunks == 4
        assert gate.expert_enter_threshold == -0.3
        assert gate.expert_patience_chunks == 6
        assert gate.expert_warmup_chunks == 2
    cfg.actor_switch.enter_threshold = 0.1
    with caplog.at_level(logging.WARNING):
        gate = SteamRoutingGate(_FakeSteamCritic(), cfg)
    assert gate.enter_threshold == 0.1
    assert "actor_switch.enter_threshold" in caplog.text


def test_lingbotvlav2_ppo_config_uses_shared_attention_and_static_paths(
    monkeypatch, tmp_path
):
    from hydra import compose, initialize_config_dir

    root = Path(__file__).resolve().parents[2]
    monkeypatch.setenv("REPO_PATH", str(root))
    monkeypatch.setenv("EMBODIED_PATH", str(root / "examples/embodiment"))
    monkeypatch.setenv("ROBOTWIN_ASSETS_PATH", str(tmp_path / "assets"))
    for name in ("LINGBOT_VLA_V2_PATH", "LINGBOT_VLA_V2_ROBOTWIN_ROOT", "QWEN3VL_PATH"):
        monkeypatch.delenv(name, raising=False)

    with initialize_config_dir(
        config_dir=str(root / "examples/embodiment/config"), version_base="1.1"
    ):
        cfg = compose(config_name="robotwin_click_bell_ppo_lingbotvlav2")
    OmegaConf.resolve(cfg)

    assert cfg.actor.model.lingbotvlav2.attention_implementation == "eager"
    assert (
        cfg.actor.model.model_path
        == "/path/to/lingbot-vla-v2-6b-robotwin/checkpoints/global_step_50000/hf_ckpt"
    )
    assert cfg.actor.model.tokenizer_path == "/path/to/Qwen3-VL-4B-Instruct"
    assert (
        cfg.actor.model.lingbotvlav2.training_config_path
        == "/path/to/lingbot-vla-v2-6b-robotwin/lingbotvla_cli.yaml"
    )
    assert (
        cfg.actor.model.lingbotvlav2.robot_config_path
        == "/path/to/lingbot-vla-v2/configs/robot_configs/robotwin.yaml"
    )
    assert (
        cfg.actor.model.lingbotvlav2.stats_path
        == "/path/to/lingbot-vla-v2/assets/norm_stats/robotwin.json"
    )
    rollout_model_cfg = OmegaConf.merge(cfg.actor.model, cfg.rollout.model)
    assert rollout_model_cfg.model_path == cfg.actor.model.model_path
    assert rollout_model_cfg.lingbotvlav2.attention_implementation == "eager"


@pytest.mark.parametrize(
    ("config_dir", "config_name", "ranks", "static_paths"),
    [
        (
            "examples/embodiment/config",
            "robotwin_click_bell_grpo_lingbotvlav2",
            4,
            True,
        ),
        (
            "examples/embodiment/config",
            "robotwin_hanging_mug_grpo_lingbotvlav2",
            4,
            True,
        ),
        ("tests/e2e_tests/embodied", "robotwin_grpo_lingbotvlav2", 2, False),
    ],
)
def test_lingbotvlav2_grpo_configs_compose(
    monkeypatch, config_dir, config_name, ranks, static_paths
):
    from hydra import compose, initialize_config_dir

    from rlinf.envs.layout import EnvLayout
    from rlinf.models.embodiment.lingbotvlav2.lingbotvlav2_config import (
        validate_actor_fsdp,
        validate_batch_shape,
    )

    root = Path(__file__).resolve().parents[2]
    monkeypatch.setenv("REPO_PATH", str(root))
    monkeypatch.setenv("EMBODIED_PATH", str(root / "examples/embodiment"))
    if static_paths:
        for name in (
            "ROBOTWIN_ASSETS_PATH",
            "LINGBOT_VLA_V2_PATH",
            "LINGBOT_VLA_V2_ROBOTWIN_ROOT",
            "QWEN3VL_PATH",
        ):
            monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv("ROBOTWIN_ASSETS_PATH", "/explicit/asset")
        monkeypatch.setenv("LINGBOT_VLA_V2_PATH", "/explicit/lingbot-vla-v2")

    with initialize_config_dir(config_dir=str(root / config_dir), version_base="1.1"):
        cfg = compose(config_name=config_name)
    OmegaConf.resolve(cfg)

    assert cfg.algorithm.adv_type == "grpo" and cfg.algorithm.loss_type == "actor"
    assert not cfg.actor.model.add_value_head
    assert cfg.rollout.rollout_backend == "huggingface"
    assert cfg.rollout.model.model_path == cfg.actor.model.model_path
    assert cfg.env.train.group_size == cfg.algorithm.group_size
    if static_paths:
        assert cfg.actor.model.model_path.startswith("/path/to/")
        assert cfg.actor.model.tokenizer_path == "/path/to/Qwen3-VL-4B-Instruct"
        assert cfg.env.train.assets_path == "/path/to/robotwin_assets"
        assert cfg.env.eval.assets_path == "/path/to/robotwin_assets"
    validate_actor_fsdp(cfg.actor)
    validate_batch_shape(
        cfg,
        EnvLayout(cfg.env.train, ranks, "env.train"),
        rollout_world_size=ranks,
        actor_world_size=ranks,
        stage_num=cfg.rollout.pipeline_stage_num,
    )


def test_lingbotvlav2_standalone_eval_uses_shared_attention(monkeypatch, tmp_path):
    from hydra import compose, initialize_config_dir

    root = Path(__file__).resolve().parents[2]
    monkeypatch.setenv("EMBODIED_PATH", str(root / "examples/embodiment"))
    monkeypatch.setenv("REPO_PATH", str(root))
    monkeypatch.setenv("ROBOTWIN_ASSETS_PATH", str(tmp_path / "assets"))
    for name in ("LINGBOT_VLA_V2_PATH", "LINGBOT_VLA_V2_ROBOTWIN_ROOT", "QWEN3VL_PATH"):
        monkeypatch.delenv(name, raising=False)

    with initialize_config_dir(
        config_dir=str(root / "evaluations/robotwin"), version_base="1.1"
    ):
        cfg = compose(config_name="robotwin_click_bell_lingbotvlav2_eval")
    OmegaConf.resolve(cfg)

    assert cfg.rollout.model.lingbotvlav2.attention_implementation == "eager"
    assert "enable_alignment_heads" not in cfg.rollout.model


def test_lingbotvlav2_sft_eval_config_matches_training_heads(monkeypatch):
    from hydra import compose, initialize_config_dir

    import rlinf.config as config_module
    from rlinf.scheduler.cluster.node import NodeGroupInfo, NodeInfo
    from rlinf.scheduler.hardware import Accelerator, HardwareInfo, HardwareResource

    root = Path(__file__).resolve().parents[2]
    monkeypatch.setenv("EMBODIED_PATH", str(root / "examples/embodiment"))
    monkeypatch.setenv("REPO_PATH", str(root))
    for name in (
        "ROBOTWIN_ASSETS_PATH",
        "LINGBOT_VLA_V2_PATH",
        "LINGBOT_VLA_V2_ROBOTWIN_ROOT",
        "QWEN3VL_PATH",
    ):
        monkeypatch.delenv(name, raising=False)

    node = NodeInfo(
        node_labels=[],
        node_rank=0,
        ray_id="test-node",
        node_ip="127.0.0.1",
        num_cpus=16,
        python_interpreter_path=sys.executable,
        default_env_vars={},
        env_vars={},
        hardware_resources=[
            HardwareResource(
                type=Accelerator.HW_TYPE,
                infos=[
                    HardwareInfo(type=Accelerator.HW_TYPE, model="NV_GPU:Mock")
                    for _ in range(2)
                ],
            )
        ],
    )
    group = NodeGroupInfo(label=NodeGroupInfo.DEFAULT_GROUP_LABEL, nodes=[node])
    cluster = SimpleNamespace(
        get_node_group=lambda label=None: group,
        get_node_info=lambda rank: node,
    )
    monkeypatch.setattr(config_module, "Cluster", lambda *args, **kwargs: cluster)

    with initialize_config_dir(
        config_dir=str(root / "evaluations/robotwin"), version_base="1.1"
    ):
        cfg = compose(config_name="robotwin_click_bell_lingbotvlav2_sft_eval")
    OmegaConf.resolve(cfg)
    validate_embodied_cfg(cfg)

    assert cfg.runner.ckpt_path == "/path/to/full_weights.pt"
    assert cfg.env.eval.assets_path == "/path/to/robotwin_assets"
    assert cfg.rollout.model.model_path == "/path/to/lingbot-vla-v2-6b"
    assert cfg.rollout.model.tokenizer_path == "/path/to/Qwen3-VL-4B-Instruct"
    assert "config_path" not in cfg.rollout.model.lingbotvlav2
    assert "robot_config_root" not in cfg.rollout.model.lingbotvlav2
    assert (
        cfg.rollout.model.lingbotvlav2.training_config_path == "/path/to/robotwin.yaml"
    )
    assert (
        cfg.rollout.model.lingbotvlav2.robot_config_path
        == "/path/to/lingbot-vla-v2/configs/robot_configs/robotwin.yaml"
    )
    assert (
        cfg.rollout.model.lingbotvlav2.stats_path
        == "/path/to/lingbot-vla-v2/assets/norm_stats/robotwin.json"
    )
    assert cfg.rollout.model.add_value_head is False
    assert "enable_alignment_heads" not in cfg.rollout.model
    assert cfg.rollout.model.lingbotvlav2.attention_implementation == "eager"


def test_entropy_temperatures_are_tuned_per_env_and_keep_scalar_checkpoints():
    from rlinf.models.embodiment.modules.entropy_tunning import EntropyTemperature

    temperature = EntropyTemperature(initial_alpha=0.1, num_temperatures=2)
    with torch.no_grad():
        temperature.base_alpha[1] += 1.0

    # Index -1 marks a demo sample, which belongs to no env.
    alpha = temperature.sample_alpha(torch.tensor([1, 0, -1]))

    assert alpha.shape == (3, 1)
    assert alpha[0, 0] > alpha[1, 0]
    assert torch.isclose(alpha[2, 0], temperature.temperatures().mean())
    assert temperature.sample_alpha(None) == temperature.temperatures().mean()

    # One temperature keeps the 0-dim parameter that checkpoints already hold.
    single = EntropyTemperature(initial_alpha=0.1)
    assert single.state_dict()["base_alpha"].shape == torch.Size([])
    single.load_state_dict({"base_alpha": torch.tensor(0.5)})
    expected = torch.nn.functional.softplus(torch.tensor(0.5))
    assert torch.allclose(
        single.sample_alpha(torch.tensor([0, -1])), expected.expand(2, 1)
    )


@pytest.mark.parametrize(
    ("detach_critic_input", "use_vlm_value", "expect_vl_grad", "expect_state_grad"),
    [
        pytest.param(True, False, False, False, id="detached-vl-and-state"),
        pytest.param(True, True, False, False, id="detached-vl-only"),
        pytest.param(False, False, True, True, id="attached-vl-and-state"),
        pytest.param(False, True, True, False, id="attached-vl-only"),
        pytest.param(None, False, True, True, id="default-vl-and-state"),
        pytest.param(None, True, True, False, id="default-vl-only"),
    ],
)
def test_gr00t_n1d7_value_gradient_routing(
    monkeypatch, detach_critic_input, use_vlm_value, expect_vl_grad, expect_state_grad
):
    # Delayed-env tests stub imageio; vendor imports need its real module spec.
    if isinstance(sys.modules.get("imageio"), MagicMock):
        monkeypatch.delitem(sys.modules, "imageio")
    pytest.importorskip("imageio")
    config_module = pytest.importorskip("gr00t.configs.model.gr00t_n1d7")
    pytest.importorskip("gr00t.model.gr00t_n1d7.gr00t_n1d7")
    pytest.importorskip("gr00t.model.gr00t_n1d7.processing_gr00t_n1d7")
    from rlinf.models.embodiment.gr00t.gr00t_n1d7.gr00t_action_model import (
        FlowMatchingActionHeadForRLActionPrediction,
    )

    # Construct only the action head; no pretrained backbone or processor loads.
    config = config_module.Gr00tN1d7Config(
        backbone_embedding_dim=16,
        hidden_size=16,
        input_embedding_dim=16,
        max_state_dim=8,
        max_action_dim=7,
        action_dim=7,
        action_horizon=2,
        max_num_embodiments=1,
        state_history_length=1,
        add_pos_embed=False,
        use_alternate_vl_dit=False,
        vl_self_attention_cfg={"num_layers": 0},
        num_inference_timesteps=2,
        num_timestep_buckets=4,
        diffusion_model_cfg={
            "num_layers": 1,
            "num_attention_heads": 2,
            "attention_head_dim": 8,
            "output_dim": 16,
            "norm_type": "ada_norm",
            "dropout": 0.0,
            "final_dropout": False,
            "positional_embeddings": None,
            "interleave_self_attention": False,
        },
    )
    rl_head_config = {
        "add_value_head": True,
        "use_vlm_value": use_vlm_value,
        "value_vlm_mode": "mean_token",
    }
    if detach_critic_input is not None:
        rl_head_config["detach_critic_input"] = detach_critic_input
    head = FlowMatchingActionHeadForRLActionPrediction(
        config, rl_head_config, output_action_chunks=2
    ).float()

    # Positive activations make every value-head layer contribute to backward.
    with torch.no_grad():
        for module in head.value_head.modules():
            if isinstance(module, torch.nn.Linear):
                module.weight.fill_(0.01)
                if module.bias is not None:
                    module.bias.zero_()
    vl_features = torch.linspace(0.1, 1.0, 96).reshape(2, 3, 16).requires_grad_()
    state_features = torch.linspace(0.2, 1.1, 32).reshape(2, 1, 16).requires_grad_()

    # Detachment must change gradient ownership, never the predicted values.
    head.rl_config["detach_critic_input"] = False
    with torch.no_grad():
        attached_values = head.get_value(vl_features, state_features)
    if detach_critic_input is None:
        head.rl_config.pop("detach_critic_input")
    else:
        head.rl_config["detach_critic_input"] = detach_critic_input
    values = head.get_value(vl_features, state_features)
    assert values.shape == (2,)
    torch.testing.assert_close(values, attached_values, rtol=0, atol=0)
    values.sum().backward()

    for parameter in head.value_head.parameters():
        assert parameter.grad is not None
        assert torch.count_nonzero(parameter.grad).item() > 0
    for features, expect_grad in (
        (vl_features, expect_vl_grad),
        (state_features, expect_state_grad),
    ):
        if expect_grad:
            assert features.grad is not None
            assert torch.count_nonzero(features.grad).item() > 0
        else:
            assert features.grad is None


def _accelerator_device() -> torch.device:
    """Device the OpenVLA checkpoint smoke test should run on."""
    npu = getattr(torch, "npu", None)
    if npu is not None and npu.is_available():
        return torch.device("npu")
    musa = getattr(torch, "musa", None)
    if musa is not None and musa.is_available():
        return torch.device("musa")
    if torch.cuda.is_available():
        return torch.device("cuda")
    pytest.fail("OpenVLA accelerator test found no NPU, MUSA, or CUDA device")


def _openvla_checkpoint(env_var: str, default: str) -> str:
    path = os.environ.get(env_var, default)
    if not os.path.isdir(path):
        pytest.fail(f"OpenVLA checkpoint directory does not exist: {path}")
    return path


def _skip_unless_openvla_accelerator_test(package: str) -> None:
    """Load a real checkpoint only when the platform unit-test job asks for it."""
    if os.environ.get("RLINF_RUN_OPENVLA_ACCELERATOR_TEST") != "1":
        pytest.skip("set RLINF_RUN_OPENVLA_ACCELERATOR_TEST=1 to load this checkpoint")
    pytest.importorskip(package)


def _rgb_observation(task: str) -> dict:
    return {
        "task_descriptions": [task],
        "main_images": torch.randint(0, 255, (1, 224, 224, 3), dtype=torch.uint8),
        "states": torch.zeros(1, 8),
    }


def test_openvla_predicts_a_finite_action_on_the_accelerator():
    _skip_unless_openvla_accelerator_test("prismatic")
    from rlinf.models.embodiment.openvla import get_model

    model_path = _openvla_checkpoint(
        "RLINF_OPENVLA_MODEL_PATH", "/workspace/dataset/openvla-7b"
    )
    cfg = OmegaConf.create(
        {
            "model_path": model_path,
            "precision": "bf16",
            "action_dim": 7,
            "num_action_chunks": 1,
            "use_proprio": False,
            "unnorm_key": "bridge_orig",
            "center_crop": True,
            "hidden_size": 4096,
            "add_value_head": False,
            "max_prompt_length": 30,
            "is_lora": False,
            "attn_implementation": "flash_attention_2",
            "low_cpu_mem_usage": True,
            "trust_remote_code": True,
        }
    )
    device = _accelerator_device()
    model = get_model(cfg, torch_dtype=torch.bfloat16).to(device).eval()

    actions, result = model.predict_action_batch(
        env_obs=_rgb_observation("pick up the carrot"),
        do_sample=False,
        max_new_tokens=7,
    )

    assert tuple(actions.shape) == (1, 1, 7)
    assert torch.isfinite(actions).all()
    assert torch.isfinite(result["prev_logprobs"]).all()


def test_openvla_oft_predicts_a_finite_action_on_the_accelerator():
    _skip_unless_openvla_accelerator_test("prismatic")
    from rlinf.models.embodiment.openvla_oft import get_model

    model_path = _openvla_checkpoint(
        "RLINF_OPENVLA_OFT_MODEL_PATH",
        "/workspace/dataset/Openvla-oft-SFT-libero-goal-traj1",
    )
    cfg = OmegaConf.create(
        {
            "model_type": "openvla_oft",
            "implement_version": "rlinf",
            "model_path": model_path,
            "precision": "bf16",
            "action_dim": 7,
            "num_action_chunks": 8,
            "use_proprio": False,
            "use_film": False,
            "unnorm_key": "libero_goal_no_noops",
            "center_crop": True,
            "max_prompt_length": 128,
            "hidden_size": 4096,
            "add_value_head": False,
            "num_images_in_input": 1,
            "is_lora": False,
            "low_cpu_mem_usage": True,
            "trust_remote_code": True,
        }
    )
    device = _accelerator_device()
    model = get_model(cfg, torch_dtype=torch.bfloat16).to(device).eval()

    actions, result = model.predict_action_batch(
        env_obs=_rgb_observation("open the drawer"),
        do_sample=False,
    )

    assert tuple(actions.shape) == (1, 8, 7)
    assert torch.isfinite(actions).all()
    assert torch.isfinite(result["prev_logprobs"]).all()


@pytest.fixture
def phyai_http_worker(monkeypatch):
    from rlinf.workers.rollout.phyai import PhyAIGatewayRolloutWorker

    def init_scheduler(worker):
        worker._rank = 0
        worker._world_size = 1
        worker._group_name = "RolloutGroup"
        worker._logger = logging.getLogger("phyai-http-test")
        worker._stacklevel = 1

    monkeypatch.setattr(Worker, "__init__", init_scheduler)
    cfg = _phyai_cfg(only_eval=True)
    return PhyAIGatewayRolloutWorker(cfg)


def test_phyai_http_request_preserves_raw_observations(phyai_http_worker):
    obs = _phyai_env_obs()
    obs["states"] = obs["states"].double()
    payload, state = phyai_http_worker.build_phyai_request(
        {**obs, "_rlinf_stage_id": 2, "_rlinf_reset": True}
    )
    assert payload["model"] == payload["model_name"] == "pi05"
    assert payload["observation"]["main_images"] is obs["main_images"]
    assert payload["observation"]["states"].dtype is torch.float32
    assert torch.equal(payload["observation"]["states"], obs["states"].float())
    assert payload["metadata"] == {
        "mode": "eval",
        "batch_size": 2,
        "stage_id": 2,
        "reset": True,
    }
    assert payload["requested_action_horizon"] == 5
    assert state == {"batch_size": 2, "requested_action_horizon": 5}
    assert "_rlinf_stage_id" not in payload["observation"]
    actions, info = phyai_http_worker.parse_phyai_response(
        {"actions": np.zeros((2, 5, 7), dtype=np.float32)}, state
    )
    assert actions.shape == (2, 5, 7)
    assert info == {}


@pytest.mark.parametrize("shape", [(2, 4, 7), (2, 5, 32)])
def test_phyai_http_response_rejects_shape_mismatches(phyai_http_worker, shape):
    with pytest.raises(RuntimeError, match="Expected PhyAI action shape"):
        phyai_http_worker.parse_phyai_response(
            {"actions": np.zeros(shape, dtype=np.float32)},
            {"batch_size": 2, "requested_action_horizon": 5},
        )


def test_phyai_http_response_rejects_nonfinite_values(phyai_http_worker):
    with pytest.raises(RuntimeError, match="finite"):
        phyai_http_worker.parse_phyai_response(
            {"actions": np.full((2, 5, 7), np.nan, dtype=np.float32)},
            {"batch_size": 2, "requested_action_horizon": 5},
        )


@pytest.mark.parametrize("codec", ["lz4", "zstd"])
def test_phyai_http_merge_decompresses_images_and_keeps_epoch_end(
    phyai_http_worker, codec
):
    from rlinf.utils.obs_compression import compress_obs, infer_obs_batch_size

    obs = _phyai_env_obs()
    compressed = compress_obs(
        {"obs": obs, "eval_epoch_done": True},
        {"enable": True, "codec": codec, "level": 1},
    )
    assert infer_obs_batch_size(compressed) == 2
    merged = phyai_http_worker._merge_obs_batches([compressed])
    assert torch.equal(merged["obs"]["main_images"], obs["main_images"])
    assert torch.equal(merged["obs"]["wrist_images"], obs["wrist_images"])
    assert merged["eval_epoch_done"]
    assert not merged["reset"]


def test_phyai_http_evaluate_stops_without_predicting_after_epoch_end(
    monkeypatch, phyai_http_worker
):
    received = []
    sent = []
    predictions = []
    phyai_http_worker.n_eval_chunk_steps = 3
    actions = torch.zeros(2, 5, 7)

    class ReceiveResult:
        def __init__(self, payload):
            self.payload = payload

        async def async_wait(self):
            return self.payload

    def recv_from(**kwargs):
        received.append(kwargs)
        batch = {"obs": _phyai_env_obs(), "eval_epoch_done": len(received) == 2}
        return ReceiveResult(kwargs["merge_fn"]([batch]))

    def predict(obs, mode):
        predictions.append((obs, mode))
        return actions, {}

    monkeypatch.setattr(phyai_http_worker, "recv_from", recv_from)
    monkeypatch.setattr(
        phyai_http_worker, "send_to", lambda **kwargs: sent.append(kwargs)
    )
    monkeypatch.setattr(phyai_http_worker, "predict", predict)
    asyncio.run(phyai_http_worker.evaluate("observations", "actions"))
    assert len(received) == 2
    assert len(predictions) == len(sent) == 1
    assert sent[0]["channel"] == "actions"
    assert sent[0]["route_key"] == 0
    assert torch.equal(sent[0]["data"], actions)


def test_phyai_http_initialization_requires_gateway_urls(phyai_http_worker):
    with pytest.raises(RuntimeError, match="Expected Gateway URLs"):
        asyncio.run(phyai_http_worker.init_worker())
    phyai_http_worker.set_phyai_server_urls(["http://localhost:30000/"])
    asyncio.run(phyai_http_worker.init_worker())
    assert phyai_http_worker.http_server_url == "http://localhost:30000"


def test_phyai_http_predict_posts_msgpack_to_actions_endpoint(phyai_http_worker):
    """Exercise predict end to end against a fake HTTP boundary.

    The other PhyAI HTTP worker tests patch predict itself, so the
    request builder, the MessagePack POST, and the response parser are never
    wired together. This replaces only the transport, so a regression in any
    of those three steps fails here.
    """
    calls = []
    phyai_http_worker.set_phyai_server_urls(["http://localhost:30000"])
    asyncio.run(phyai_http_worker.init_worker())
    phyai_http_worker.http_client = SimpleNamespace(
        post=lambda path, body, **kwargs: (
            calls.append((path, body, kwargs))
            or {"actions": np.zeros((2, 5, 7), dtype=np.float32)}
        )
    )
    actions, info = phyai_http_worker.predict(_phyai_env_obs(), mode="eval")
    assert len(calls) == 1
    path, body, kwargs = calls[0]
    assert path == "/v1/actions/generations"
    assert body["model"] == body["model_name"] == "pi05"
    assert (
        body["requested_action_horizon"]
        == phyai_http_worker.model_cfg.num_action_chunks
    )
    assert body["metadata"]["batch_size"] == 2
    assert kwargs == {
        "msgpack": True,
        "timeout_s": phyai_http_worker._http_timeout_s,
        "max_retries": phyai_http_worker._http_max_retries,
        "retry_backoff_s": phyai_http_worker._http_retry_backoff_s,
    }
    assert actions.shape == (2, 5, 7)
    assert actions.dtype is torch.float32
    assert info == {}


def test_phyai_http_example_uses_pi05_model_contract(monkeypatch):
    from hydra import compose, initialize_config_dir

    from rlinf.config import validate_only_eval_rollout_model

    repo = Path(__file__).resolve().parents[2]
    monkeypatch.setenv("EMBODIED_PATH", str(repo / "examples/embodiment"))
    with initialize_config_dir(
        config_dir=str(repo / "evaluations/libero"), version_base=None
    ):
        cfg = compose(config_name="libero_spatial_pi05_eval_phyai")
        cfg_override = compose(
            config_name="libero_spatial_pi05_eval_phyai",
            overrides=["rollout.phyai.gateway_url=http://127.0.0.1:8080"],
        )
    validate_only_eval_rollout_model(cfg.rollout.model)
    assert cfg.rollout.model.action_dim == 7
    assert cfg.rollout.model.num_action_chunks == 16
    assert cfg.rollout.phyai.serving_mode == "gateway"
    assert cfg.rollout.phyai.model_name == "pi05"
    assert cfg.rollout.phyai.gateway_url is None
    assert cfg.rollout.phyai.max_batch_size == 8
    assert cfg.runner.logger.log_path == "../results"
    assert cfg.rollout.phyai.server.plugin == "pi05"
    assert cfg.rollout.phyai.server.adapter.args.action_dim == 7
    assert cfg_override.rollout.phyai.gateway_url == "http://127.0.0.1:8080"
    with initialize_config_dir(
        config_dir=str(repo / "tests/e2e_tests/evaluations"), version_base=None
    ):
        e2e_override = compose(
            config_name="libero_spatial_pi05_eval_phyai",
            overrides=["rollout.phyai.gateway_url=http://127.0.0.1:9090"],
        )
    assert e2e_override.rollout.phyai.gateway_url == "http://127.0.0.1:9090"
    assert e2e_override.rollout.phyai.max_batch_size == 8
    assert cfg.rollout.model.openpi.task == "eval"
    assert "action_head_cfg" not in cfg.rollout.model


def test_phyai_http_predict_microbatches_above_max_batch_size(monkeypatch):
    from rlinf.workers.rollout.phyai import PhyAIGatewayRolloutWorker

    def init_scheduler(worker):
        worker._rank = 0
        worker._world_size = 1
        worker._group_name = "RolloutGroup"
        worker._logger = logging.getLogger("phyai-http-test")
        worker._stacklevel = 1

    monkeypatch.setattr(Worker, "__init__", init_scheduler)
    cfg = _phyai_cfg(only_eval=True)
    OmegaConf.update(cfg, "rollout.phyai.max_batch_size", 2, force_add=True)
    worker = PhyAIGatewayRolloutWorker(cfg)
    worker.set_phyai_server_urls(["http://localhost:30000"])
    asyncio.run(worker.init_worker())

    seen_batches = []

    def fake_post(path, body, **kwargs):
        states = body["observation"]["states"]
        bsz = states.shape[0]
        seen_batches.append(
            (
                bsz,
                list(body["observation"]["task_descriptions"]),
                body["observation"]["extras"]["ids"].tolist(),
            )
        )
        actions = states[:, :1].unsqueeze(1).expand(bsz, 5, 7).numpy()
        return {"actions": actions}

    worker.http_client = SimpleNamespace(post=fake_post)
    obs = {
        "main_images": torch.zeros(5, 8, 8, 3, dtype=torch.uint8),
        "wrist_images": torch.zeros(5, 8, 8, 3, dtype=torch.uint8),
        "states": torch.arange(5, dtype=torch.float32).unsqueeze(1).repeat(1, 8),
        "task_descriptions": [f"task-{i}" for i in range(5)],
        "extras": {"ids": torch.arange(5)},
        "_rlinf_stage_id": 1,
        "_rlinf_reset": False,
    }
    actions, info = worker.predict(obs, mode="eval")
    assert seen_batches == [
        (2, ["task-0", "task-1"], [0, 1]),
        (2, ["task-2", "task-3"], [2, 3]),
        (1, ["task-4"], [4]),
    ]
    assert actions.shape == (5, 5, 7)
    assert actions[:, 0, 0].tolist() == [0.0, 1.0, 2.0, 3.0, 4.0]
    assert info == {}


def test_phyai_service_worker_prepare_config_and_logs(monkeypatch, tmp_path):
    import yaml

    from rlinf.workers.rollout.phyai.launcher import PhyAIServiceWorker

    def init_scheduler(worker):
        worker._rank = 0
        worker._world_size = 1
        worker._group_name = "PhyAIServiceGroup"
        worker._logger = logging.getLogger("phyai-launcher-test")
        worker._stacklevel = 1

    monkeypatch.setattr(Worker, "__init__", init_scheduler)
    ckpt_dir = tmp_path / "ckpt"
    tok_dir = tmp_path / "tok"
    ckpt_dir.mkdir()
    tok_dir.mkdir()
    cfg = OmegaConf.create(
        {
            "server": {
                "plugin": "pi05",
                "plugin_args": {"checkpoint_dir": "/old", "max_batch_size": 4},
                "server": {"host": "0.0.0.0", "port": 1111, "model_name": "old"},
                "adapter": {"args": {"tokenizer_dir": "/old_tok"}},
            },
            "checkpoint_dir": str(ckpt_dir),
            "tokenizer_dir": str(tok_dir),
            "model_name": "custom_pi05",
            "max_batch_size": 12,
            "log_dir": "relative_logs",
        }
    )
    monkeypatch.setenv("REPO_PATH", str(tmp_path))
    worker = PhyAIServiceWorker(cfg)
    cfg.max_batch_size = None
    with pytest.raises(ValueError, match="max_batch_size"):
        PhyAIServiceWorker(cfg)._prepare_server_config(55123)
    generated = worker._prepare_server_config(55123)
    try:
        rendered = yaml.safe_load(generated.read_text())
        assert rendered["server"]["host"] == "127.0.0.1"
        assert rendered["server"]["port"] == 55123
        assert rendered["server"]["model_name"] == "custom_pi05"
        assert rendered["plugin_args"]["checkpoint_dir"] == str(ckpt_dir.resolve())
        assert rendered["plugin_args"]["max_batch_size"] == 12
        assert rendered["adapter"]["args"]["tokenizer_dir"] == str(tok_dir.resolve())
    finally:
        generated.unlink(missing_ok=True)

    worker._open_logs()
    try:
        assert (tmp_path / "relative_logs" / "phyai-server-0.log").is_file()
        assert (tmp_path / "relative_logs" / "phyai-gateway-0.log").is_file()
    finally:
        worker.stop()


def test_phyai_service_worker_start_rolls_back_temp_config_on_error(
    monkeypatch, tmp_path
):
    from rlinf.workers.rollout.phyai.launcher import PhyAIServiceWorker

    def init_scheduler(worker):
        worker._rank = 0
        worker._world_size = 1
        worker._group_name = "PhyAIServiceGroup"
        worker._logger = logging.getLogger("phyai-launcher-test")
        worker._stacklevel = 1

    monkeypatch.setattr(Worker, "__init__", init_scheduler)
    ckpt_dir = tmp_path / "ckpt"
    tok_dir = tmp_path / "tok"
    ckpt_dir.mkdir()
    tok_dir.mkdir()
    cfg = OmegaConf.create(
        {
            "server": {"plugin_args": {}, "server": {}, "adapter": {"args": {}}},
            "checkpoint_dir": str(ckpt_dir),
            "tokenizer_dir": str(tok_dir),
            "max_batch_size": 8,
        }
    )
    worker = PhyAIServiceWorker(cfg)
    ports = iter([41001, 41002, 41003])
    monkeypatch.setattr(worker, "acquire_free_port", lambda: next(ports))

    created = []
    orig_prepare = worker._prepare_server_config

    def tracking_prepare(port):
        path = orig_prepare(port)
        created.append(path)
        return path

    monkeypatch.setattr(worker, "_prepare_server_config", tracking_prepare)
    monkeypatch.setattr(
        worker,
        "_open_logs",
        lambda: (_ for _ in ()).throw(OSError("disk full")),
    )

    with pytest.raises(OSError, match="disk full"):
        worker.start()

    assert len(created) == 1
    assert not created[0].exists()
    assert worker._server_config is None


def test_phyai_launcher_health_wait_fails_fast_when_server_exits(monkeypatch):
    import time

    from rlinf.workers.rollout.phyai.launcher import (
        _backend_is_healthy,
        _wait_for_gateway,
    )

    assert _backend_is_healthy(
        [{"model_name": "pi05", "endpoint": "127.0.0.1:50063", "healthy": True}],
        "pi05",
        "127.0.0.1:50063",
    )
    assert not _backend_is_healthy(
        [{"model_name": "pi05", "endpoint": "127.0.0.1:50063", "healthy": False}],
        "pi05",
        "127.0.0.1:50063",
    )

    alive_gateway = SimpleNamespace(poll=lambda: None)
    dead_server = SimpleNamespace(poll=lambda: 137)
    with pytest.raises(
        RuntimeError, match="model server exited with code 137.*phyai-server-0.log"
    ):
        _wait_for_gateway(
            alive_gateway,
            dead_server,
            "http://127.0.0.1:30000",
            "pi05",
            "127.0.0.1:50063",
            time.monotonic() + 30.0,
            server_log_path=Path("/tmp/phyai-server-0.log"),
        )

    dead_gateway = SimpleNamespace(poll=lambda: 2)
    alive_server = SimpleNamespace(poll=lambda: None)
    with pytest.raises(
        RuntimeError, match="PhyAI Gateway exited with code 2.*phyai-gateway-0.log"
    ):
        _wait_for_gateway(
            dead_gateway,
            alive_server,
            "http://127.0.0.1:30000",
            "pi05",
            "127.0.0.1:50063",
            time.monotonic() + 30.0,
            gateway_log_path=Path("/tmp/phyai-gateway-0.log"),
        )


def test_phyai_service_worker_strips_proxy_env_for_subprocesses(monkeypatch):
    import os

    from rlinf.workers.rollout.phyai.launcher import PhyAIServiceWorker

    def init_scheduler(worker):
        worker._rank = 0
        worker._world_size = 1
        worker._group_name = "PhyAIServiceGroup"
        worker._logger = logging.getLogger("phyai-launcher-test")
        worker._stacklevel = 1

    monkeypatch.setattr(Worker, "__init__", init_scheduler)
    proxy_vars = (
        "http_proxy",
        "https_proxy",
        "all_proxy",
        "grpc_proxy",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "GRPC_PROXY",
    )
    for var in proxy_vars:
        monkeypatch.setenv(var, "http://10.10.20.100:1089")

    worker = PhyAIServiceWorker(OmegaConf.create({}))

    for var in proxy_vars:
        assert var not in worker._child_env
        assert os.environ[var] == "http://10.10.20.100:1089"


def test_phyai_launcher_wait_for_gateway_bypasses_proxies_and_reports_unhealthy(
    monkeypatch, tmp_path
):
    import json
    import threading
    import time
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from rlinf.workers.rollout.phyai.launcher import _wait_for_gateway

    state = {"healthy": True}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            body = json.dumps(
                {
                    "backends": [
                        {
                            "model_name": "pi05",
                            "endpoint": "127.0.0.1:50063",
                            "healthy": state["healthy"],
                        }
                    ]
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        for var in (
            "http_proxy",
            "https_proxy",
            "all_proxy",
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "ALL_PROXY",
        ):
            monkeypatch.setenv(var, "http://127.0.0.1:1")

        alive = SimpleNamespace(poll=lambda: None)
        _wait_for_gateway(
            alive,
            alive,
            f"http://127.0.0.1:{port}",
            "pi05",
            "127.0.0.1:50063",
            time.monotonic() + 5.0,
        )

        state["healthy"] = False
        log_path = tmp_path / "phyai-gateway-0.log"
        log_path.write_text("gateway line 1\ngateway probe failed\n")
        with pytest.raises(RuntimeError) as exc_info:
            _wait_for_gateway(
                alive,
                alive,
                f"http://127.0.0.1:{port}",
                "pi05",
                "127.0.0.1:50063",
                time.monotonic() + 0.2,
                gateway_log_path=log_path,
            )
        message = str(exc_info.value)
        assert "HTTP 200 with backends=" in message
        assert "'healthy': False" in message
        assert "gateway probe failed" in message
    finally:
        server.shutdown()
        server.server_close()


def test_phyai_launcher_parent_watchdog_kills_orphaned_child(tmp_path):
    import os
    import signal
    import subprocess
    import sys
    import time

    from rlinf.workers.rollout.phyai.launcher import _WATCHDOG_BOOTSTRAP

    pid_file = tmp_path / "grandchild.pid"
    # Spawn a middle parent that launches a detached watched grandchild, then
    # SIGKILL the middle parent and verify the grandchild terminates promptly.
    mod_file = tmp_path / "_phyai_watchdog_sleep_mod.py"
    mod_file.write_text(
        "import os, pathlib, sys, time\n"
        "pathlib.Path(sys.argv[1]).write_text(str(os.getpid()))\n"
        "time.sleep(60)\n"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{tmp_path}:{env.get('PYTHONPATH', '')}"
    parent_script = (
        "import os, subprocess, sys, time\n"
        "bootstrap, pid_file = sys.argv[1], sys.argv[2]\n"
        "subprocess.Popen(\n"
        "    [sys.executable, '-c', bootstrap, str(os.getpid()), "
        "'_phyai_watchdog_sleep_mod', pid_file],\n"
        "    start_new_session=True,\n"
        ")\n"
        "time.sleep(60)\n"
    )
    parent = subprocess.Popen(
        [sys.executable, "-c", parent_script, _WATCHDOG_BOOTSTRAP, str(pid_file)],
        env=env,
    )
    grandchild_pid = None
    try:
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and not pid_file.exists():
            time.sleep(0.05)
        assert pid_file.exists(), "Watched grandchild did not start in time."
        grandchild_pid = int(pid_file.read_text().strip())

        parent.kill()
        parent.wait(timeout=5)

        kill_deadline = time.monotonic() + 5.0
        still_alive = True
        while time.monotonic() < kill_deadline:
            try:
                os.kill(grandchild_pid, 0)
            except ProcessLookupError:
                still_alive = False
                break
            stat_path = Path(f"/proc/{grandchild_pid}/stat")
            if stat_path.exists() and stat_path.read_text().split()[2] == "Z":
                still_alive = False
                break
            time.sleep(0.1)
        assert not still_alive, (
            f"Watched grandchild pid={grandchild_pid} survived parent SIGKILL."
        )
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait(timeout=5)
        if grandchild_pid is not None:
            try:
                os.kill(grandchild_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def test_steam_gate_preserves_source_state_across_rebatching(tmp_path):
    from rlinf.algorithms.rlt.rlt_steam_critical_phase_gate import SteamRoutingGate
    from rlinf.algorithms.rlt.rlt_steam_phase_head import SteamPhaseHead
    from rlinf.data.schema.embodied_types import TrajectoryKey, TrajectorySource

    head = SteamPhaseHead(input_dim=6, hidden_dim=2)
    for parameter in head.parameters():
        parameter.data.zero_()
    path = tmp_path / "head.pt"
    head.save_checkpoint(path)
    gate = SteamRoutingGate(
        _FakeSteamCritic(),
        _steam_gate_cfg(
            actor_switch={
                "enable": True,
                "phase_head_path": str(path),
                "enter_threshold": 0.4,
                "patience_chunks": 1,
                "collect_phase_features": True,
            }
        ),
    )

    def source(rank, offset=0, size=1, stage=0):
        return TrajectorySource(TrajectoryKey(0, 0, rank, stage, 0), size, offset)

    def step(pixels, sources, *, reset=None, mode="train"):
        images = torch.tensor(pixels, dtype=torch.uint8)[:, None, None, None]
        return gate.step(
            {
                "main_images": images.expand(-1, 2, 2, 3),
                "task_descriptions": ["insert"] * len(pixels),
            },
            mode=mode,
            stage_id=0,
            sources=sources,
            reset_mask=reset,
        )

    full = [source(7, size=2), source(9)]
    for _ in range(3):
        result = step([10, 20, 30], full)
    assert result.actor_switch.all() and result.expert_requested.all()
    result = step([30], [source(9)])
    assert result.actor_switch.all() and result.expert_requested.all()
    # Reordering same-source rows must also preserve their image-pair histories.
    result = step([21, 12], [source(7, offset=1), source(7)])
    torch.testing.assert_close(
        result.diagnostics["rlt_gate_score_min"][:, 0], torch.tensor([1.0, 2.0])
    )
    assert result.actor_switch.all() and result.expert_requested.all()
    result = step(
        [30, 12, 21],
        [source(9), source(7), source(7, offset=1)],
        reset=torch.tensor([False, True, False]),
    )
    assert result.actor_switch[:, 0].tolist() == [True, False, True]
    assert result.expert_requested[:, 0].tolist() == [True, False, True]
    assert result.diagnostics["rlt_gate_score_ready"][:, 0].tolist() == [
        True,
        False,
        True,
    ]
    assert torch.count_nonzero(result.phase_features[1]) == 0
    # Growing one source must not clear its existing rows or other stages/modes.
    result = step([40, 21], [source(7, offset=2), source(7, offset=1)])
    assert result.actor_switch[:, 0].tolist() == [False, True]
    assert result.expert_requested[:, 0].tolist() == [False, True]
    assert not step([30], [source(9)], mode="eval").actor_switch.any()
    assert not step([30], [source(9, stage=1)]).actor_switch.any()
    gate.reset(mode="eval")
    gate.reset(mode="train", stage_id=1)
    assert step([30], [source(9)]).expert_requested.all()
    # All ready rows still share one batched STEAM inference.
    assert 3 in gate.model.prediction_batch_sizes


def test_starvla_exposes_no_split_modules_for_fsdp_auto_wrap(starvla_preprocessing):
    from rlinf.hybrid_engines.fsdp.utils import get_fsdp_wrap_policy

    StarVLAForRLActionPrediction = importlib.import_module(
        "starvla_preprocessing_under_test.starvla_action_model"
    ).StarVLAForRLActionPrediction

    class _FakeVisionBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(8, 8, dtype=torch.bfloat16)

    class _FakeDecoderLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(8, 8, dtype=torch.bfloat16)

    class _FakeVLM(torch.nn.Module):
        _no_split_modules = ["_FakeDecoderLayer", "_FakeVisionBlock"]

        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(hidden_size=8)
            self.embed = torch.nn.Linear(8, 8, dtype=torch.bfloat16)
            self.vision = _FakeVisionBlock()
            self.layer = _FakeDecoderLayer()

    class _FakeActionHead(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = torch.nn.Linear(8, 7, dtype=torch.float32)

    class _FakeStarVLA(torch.nn.Module):
        framework_name = "QwenOFT"

        def __init__(self):
            super().__init__()
            self.qwen_vl_interface = torch.nn.Module()
            self.qwen_vl_interface.model = _FakeVLM()
            self.action_model = _FakeActionHead()
            self.norm_stats = {
                "franka": {"action": {"min": [-1.0] * 7, "max": [1.0] * 7}}
            }

    wrapper = StarVLAForRLActionPrediction(
        starvla_model=_FakeStarVLA(),
        action_dim=7,
        num_action_chunks=2,
        add_value_head=False,
        unnorm_key="franka",
    )
    assert wrapper._no_split_modules == [
        "_FakeDecoderLayer",
        "_FakeVisionBlock",
    ]
    wrap_policy = get_fsdp_wrap_policy(
        wrapper,
        OmegaConf.create({"wrap_policy": {}, "use_orig_params": False}),
        is_lora=False,
        model_type="starvla",
    )
    wrapped = {
        name
        for name, sub in wrapper.named_modules()
        if sub is not wrapper
        and wrap_policy(
            module=sub,
            recurse=False,
            nonwrapped_numel=sum(p.numel() for p in sub.parameters()),
        )
    }
    assert wrapped == {
        "starvla_model.qwen_vl_interface.model.vision",
        "starvla_model.qwen_vl_interface.model.layer",
    }
    # The head is called as a plain method (``action_model.predict_action``),
    # so an FSDP unit of its own would never unshard its parameters.
    assert "starvla_model.action_model" not in wrapped


def test_abot_m0_override_vggt_model_path_redirects_and_restores(monkeypatch):
    import sys
    import types

    from rlinf.models.embodiment.abot_m0.abot_m0_action_model import (
        _override_vggt_model_path,
    )

    calls: list[str] = []

    class _BaseMixin:
        @classmethod
        def from_pretrained(cls, model_id, *args, **kwargs):
            calls.append(model_id)
            return SimpleNamespace(cls=cls, model_id=model_id)

    class _FakeVGGT(_BaseMixin):
        pass

    vggt_pkg = types.ModuleType("vggt")
    vggt_models = types.ModuleType("vggt.models")
    vggt_mod = types.ModuleType("vggt.models.vggt")
    vggt_mod.VGGT = _FakeVGGT
    monkeypatch.setitem(sys.modules, "vggt", vggt_pkg)
    monkeypatch.setitem(sys.modules, "vggt.models", vggt_models)
    monkeypatch.setitem(sys.modules, "vggt.models.vggt", vggt_mod)

    monkeypatch.delenv("VGGT_MODEL_PATH", raising=False)
    with _override_vggt_model_path():
        _FakeVGGT.from_pretrained("facebook/VGGT-1B")
    assert calls == ["facebook/VGGT-1B"]

    monkeypatch.setenv("VGGT_MODEL_PATH", "/local/VGGT-1B")
    with _override_vggt_model_path():
        _FakeVGGT.from_pretrained("facebook/VGGT-1B")
        _FakeVGGT.from_pretrained("other/model")
    assert "from_pretrained" not in _FakeVGGT.__dict__
    _FakeVGGT.from_pretrained("facebook/VGGT-1B")
    assert calls == [
        "facebook/VGGT-1B",
        "/local/VGGT-1B",
        "other/model",
        "facebook/VGGT-1B",
    ]


def test_openvla_prepare_observation_accepts_5d_multi_image_tensors():
    model = _small_openvla()
    seen_shapes: list[tuple[int, ...]] = []
    orig_processor = model.input_processor

    def recording_processor(*, text, images, padding, max_length):
        seen_shapes.append(tuple(images.shape))
        return orig_processor(
            text=text, images=images, padding=padding, max_length=max_length
        )

    model.input_processor = recording_processor
    obs_4d = {
        "main_images": torch.randint(0, 256, (2, 4, 5, 3), dtype=torch.uint8),
        "task_descriptions": ["pick", "place"],
    }
    obs_5d = {
        "main_images": torch.randint(0, 256, (2, 3, 4, 5, 3), dtype=torch.uint8),
        "task_descriptions": ["pick", "place"],
    }
    model._prepare_observation(obs_4d)
    model._prepare_observation(obs_5d)
    assert seen_shapes == [(2, 1, 3, 4, 5), (2, 3, 3, 4, 5)]


def test_npu_flash_attention_cache_defaults_softmax_scale_and_evicts_dead_keys(
    monkeypatch,
):
    import gc
    import math
    import weakref

    from transformers import modeling_flash_attention_utils as flash_utils
    from transformers.integrations import npu_flash_attention as native_flash

    from rlinf.models.embodiment.gr00t import npu_common
    from rlinf.scheduler import AcceleratorType

    cache = npu_common._TensorMetadataCache(lambda t: t.clone())
    ephemeral = torch.ones(3)
    cached_ref = weakref.ref(cache.get(ephemeral))
    assert cached_ref() is not None
    assert len(cache.entries) == 1
    del ephemeral
    gc.collect()
    assert cached_ref() is None
    assert not cache.entries

    scales: list[float] = []

    def fake_fusion_attention(q, k, v, num_heads, *args, **kwargs):
        scale = kwargs.get("scale")
        assert isinstance(scale, float), f"Expected float scale, got {scale!r}"
        scales.append(scale)
        return (q,)

    monkeypatch.setattr(Worker, "accelerator_type", AcceleratorType.NPU)
    monkeypatch.setattr(Worker, "torch_device_type", "cpu")
    monkeypatch.setattr(
        npu_common,
        "torch_npu",
        SimpleNamespace(npu_fusion_attention=fake_fusion_attention),
        raising=False,
    )
    monkeypatch.delattr(native_flash, "get_attn_mask_npu", raising=False)
    monkeypatch.setattr(native_flash, "SPARSE_MODE", 2, raising=False)
    monkeypatch.setattr(
        flash_utils,
        "flash_attn_func",
        native_flash.npu_flash_attn_func,
        raising=False,
    )
    monkeypatch.setattr(
        flash_utils,
        "flash_attn_varlen_func",
        native_flash.npu_flash_attn_varlen_func,
        raising=False,
    )
    monkeypatch.setattr(
        flash_utils,
        "_get_unpad_data",
        flash_utils._get_unpad_data,
        raising=False,
    )

    assert npu_common.install_npu_flash_attention_cache()
    q_bsnd = torch.randn(2, 5, 4, 16)
    flash_utils.flash_attn_func(q_bsnd, q_bsnd, q_bsnd)
    flash_utils.flash_attn_func(q_bsnd, q_bsnd, q_bsnd, softmax_scale=0.125)
    q_tnd = torch.randn(7, 4, 16)
    cu = torch.tensor([0, 3, 7], dtype=torch.int32)
    flash_utils.flash_attn_varlen_func(q_tnd, q_tnd, q_tnd, cu, cu)
    assert len(scales) == 3
    assert math.isclose(scales[0], 16**-0.5)
    assert math.isclose(scales[1], 0.125)
    assert math.isclose(scales[2], 16**-0.5)


def test_starvla_predict_action_batch_gates_device_images_by_vlm_and_head(
    starvla_preprocessing, monkeypatch
):
    starvla_mod = importlib.import_module(
        "starvla_preprocessing_under_test.starvla_action_model"
    )
    StarVLAForRLActionPrediction = starvla_mod.StarVLAForRLActionPrediction

    seen_devices: list = []
    orig_build = starvla_mod.data_pipeline_utils.build_examples_from_env_obs

    def record_build(*, env_obs, image_device=None, **kwargs):
        seen_devices.append(image_device)
        return orig_build(env_obs=env_obs, image_device=image_device, **kwargs)

    monkeypatch.setattr(
        starvla_mod.data_pipeline_utils,
        "build_examples_from_env_obs",
        record_build,
    )
    monkeypatch.setattr(
        starvla_mod.vlm_input_utils,
        "resolve_vlm_interface",
        lambda _: SimpleNamespace(processor=object()),
    )
    monkeypatch.setattr(
        starvla_mod,
        "get_rollout_handler",
        lambda _: (
            lambda model, **kw: {
                "output": {"normalized_actions": np.zeros((1, 2, 7), dtype=np.float32)},
                "model_inputs": {},
                "forward_inputs": {},
            }
        ),
    )
    monkeypatch.setattr(
        starvla_mod.action_space_utils,
        "unnormalize_actions_for_env",
        lambda normalized_actions, **kw: normalized_actions,
    )

    obs = {
        "main_images": torch.zeros((1, 4, 4, 3), dtype=torch.uint8),
        "task_descriptions": ["pick"],
    }
    for vlm_type, head_type in (
        ("qwen", "oft"),
        ("florence", "oft"),
        ("qwen", "dual"),
    ):
        wrapper = torch.nn.Module()
        wrapper.__class__ = StarVLAForRLActionPrediction
        wrapper.p = torch.nn.Parameter(torch.zeros(1))
        wrapper.starvla_model = torch.nn.Module()
        wrapper.vlm_type = vlm_type
        wrapper.action_head_type = head_type
        wrapper.state_adapter_type = "none"
        wrapper.enable_state_input = False
        wrapper.action_dim = 7
        wrapper.num_action_chunks = 2
        wrapper._action_norm_stats = _FRANKA_ACTION_STATS
        wrapper.policy_setup = "franka"
        wrapper.predict_action_batch(
            obs, calculate_logprobs=False, calculate_values=False, mode="eval"
        )

    assert seen_devices == [torch.device("cpu"), None, None]


def test_mlp_policy_cuda_graph_falls_back_to_eager_for_uncaptured_batch_size(
    monkeypatch,
):
    from rlinf.models.embodiment.mlp_policy.mlp_policy import MLPPolicy

    policy = MLPPolicy(
        obs_dim=4,
        action_dim=2,
        num_action_chunks=1,
        add_value_head=True,
        add_q_head=False,
    )
    replayed = []

    class FakeManager:
        def replay(self, graph_name, inputs):
            replayed.append((graph_name, inputs["states"].shape[0]))
            action, chunk_actions, chunk_logprobs, chunk_values = (
                policy._eager_generate_actions(inputs["states"], "train", True)
            )
            return {
                "action": action,
                "chunk_actions": chunk_actions,
                "chunk_logprobs": chunk_logprobs,
                "chunk_values": chunk_values,
            }

    policy.cuda_graph_manager = FakeManager()
    monkeypatch.setattr(policy, "capture_action_generation", lambda **kwargs: None)
    policy.capture_cuda_graph(train_batch_size=4, eval_batch_size=2)

    actions, _, _, _ = policy._generate_actions(
        torch.zeros(4, 4), mode="train", calculate_values=True
    )
    assert actions.shape == (4, 2)
    assert len(replayed) == 1

    smaller_actions, _, _, _ = policy._generate_actions(
        torch.zeros(2, 4), mode="train", calculate_values=True
    )
    assert smaller_actions.shape == (2, 2)
    assert len(replayed) == 1


@pytest.mark.parametrize("pre_weight", [0.0, 0.1, 0.01])
@pytest.mark.parametrize("image_size,max_tokens", [(224, 35), (32, 7)])
def test_refl_config_composes(monkeypatch, pre_weight, image_size, max_tokens):
    from hydra import compose, initialize_config_dir

    repo = Path(__file__).resolve().parents[2]
    monkeypatch.setenv("REPO_PATH", str(repo))
    monkeypatch.setenv("DIFFUSION_PATH", str(repo / "examples/diffusion"))
    with initialize_config_dir(
        config_dir=str(repo / "examples/diffusion/config"), version_base="1.1"
    ):
        cfg = compose(
            config_name="sd3_refl_imagereward",
            overrides=[
                f"algorithm.refl_pre_loss_weight={pre_weight}",
                f"actor.refl_reward_model.image_size={image_size}",
                f"actor.refl_reward_model.max_tokens={max_tokens}",
            ],
        )
        OmegaConf.resolve(cfg)
    from rlinf.config import validate_refl_cfg

    validate_refl_cfg(cfg)
    assert cfg.algorithm.loss_type == "embodied_refl"
    assert "refl_sampling" not in cfg.algorithm
    assert cfg.actor.model.sd3.rl_mode == "refl"
    assert cfg.actor.refl_reward_model.type == "image_reward"
    assert cfg.actor.refl_reward_model.image_size == image_size
    assert cfg.actor.refl_reward_model.max_tokens == max_tokens
    assert cfg.env.eval.reward.image_size == image_size
    assert cfg.env.eval.reward.max_tokens == max_tokens
    assert cfg.actor.refl_pre_data.num_workers == 0
    assert cfg.algorithm.refl_pre_loss_weight == pre_weight
    assert cfg.env.train is None
    assert cfg.actor.refl_data.type == "visual.prompt_dataset"
    assert cfg.actor.refl_samples_per_step == 512
    assert cfg.env.eval.reward.model_path == cfg.actor.refl_reward_model.model_path
    assert cfg.env.eval.sequential_eval
    assert cfg.runner.max_epochs == cfg.runner.max_steps == 50
    assert cfg.runner.val_check_interval == cfg.runner.save_interval == 10
    assert cfg.actor.micro_batch_size == 1
    assert cfg.actor.global_batch_size == 64
    assert cfg.env.eval.total_num_envs == 4
    assert cfg.env.eval.rollout_epoch == 128
    assert cfg.env.eval.reward.batch_size == 1
    assert cfg.rollout.rollout_backend == "huggingface"
    assert "generation_backend" not in cfg.rollout
    assert not {
        "kl_penalty",
        "kl_penalty_type",
        "kl_beta",
        "entropy_bonus",
        "clip_ratio_high",
        "clip_ratio_low",
        "clip_ratio_c",
    }.intersection(cfg.algorithm)


class _VectorPolicy(torch.nn.Module, BasePolicy):
    forward = BasePolicy.forward

    def __init__(self):
        super().__init__()
        self.projection = torch.nn.Linear(3, 4)

    def default_forward(self, features):
        return self.projection(features)

    def predict_action_batch(self, env_obs, **kwargs):
        return self.default_forward(env_obs["features"]), {}

    def refl_forward(self, forward_inputs, xt_source="rollout", **kwargs):
        return {"samples": self.default_forward(forward_inputs["features"])}


class _VectorScorer(torch.nn.Module):
    def __init__(self, target, device):
        super().__init__()
        self.target = torch.nn.Parameter(
            torch.full((4,), target, device=device), requires_grad=False
        )

    def forward(self, samples, forward_inputs):
        error = samples - self.target - forward_inputs["offset"]
        return -error.square().flatten(1).mean(1)


def test_refl_scorer_supports_non_image_samples_and_policy_gradients():
    register_refl_scorer(
        "test_vector_reward", lambda cfg, device: _VectorScorer(cfg["target"], device)
    )
    scorer = build_refl_scorer({"type": "test_vector_reward", "target": 0.5}, "cpu")
    policy = _VectorPolicy()
    samples = policy(
        forward_type=ForwardType.REFL,
        forward_inputs={"features": torch.ones(2, 5, 3)},
    )["samples"]
    rewards = scorer(samples, {"offset": torch.zeros(2, 5, 4)})
    assert rewards.shape == (2,) and torch.isfinite(rewards).all()
    torch.nn.functional.relu(2 - rewards).mean().backward()
    assert policy.projection.weight.grad is not None
    assert policy.projection.weight.grad.abs().sum() > 0
    assert all(not p.requires_grad and p.grad is None for p in scorer.parameters())
    with pytest.raises(ValueError, match="already registered"):
        register_refl_scorer("test_vector_reward", lambda cfg, device: scorer)


def test_refl_scorer_rejects_invalid_registration_and_unknown_types():
    with pytest.raises(ValueError, match="non-empty"):
        register_refl_scorer("", lambda cfg, device: None)
    with pytest.raises(TypeError, match="callable"):
        register_refl_scorer("invalid_builder", None)
    with pytest.raises(ValueError, match="Unknown ReFL scorer 'unknown'"):
        build_refl_scorer({"type": "unknown"}, "cpu")


class _ExternalImageReward(torch.nn.Module):
    """Small replacement for the external checkpoint, not the RLinf scorer."""

    def __init__(self, tokenizer):
        super().__init__()
        self.projection = torch.nn.Linear(3, 1)
        self.blip = SimpleNamespace(tokenizer=tokenizer)
        self.image_shapes = []

    def score_gard(self, input_ids, attention_mask, pixels):
        self.image_shapes.append(pixels.shape)
        return self.projection(pixels.mean(dim=(-2, -1)))


@pytest.fixture
def image_reward_package(tmp_path, monkeypatch):
    pytest.importorskip("torchvision")
    from transformers import BertTokenizer

    vocab = tmp_path / "vocab.txt"
    vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\na\nfox\ncat\n")
    external_model = _ExternalImageReward(BertTokenizer(vocab_file=str(vocab)))
    reward_package = ModuleType("ImageReward")
    reward_package.load = lambda *args, **kwargs: external_model
    monkeypatch.setitem(sys.modules, "ImageReward", reward_package)
    reward_cfg = {
        "model_path": "local-checkpoint",
        "med_config": "local-config",
        "precision": "fp32",
    }
    return reward_cfg, external_model


@pytest.mark.parametrize("scorer_type", [None, "image_reward"])
@pytest.mark.parametrize("preprocess_cfg", [{}, {"image_size": 32, "max_tokens": 7}])
def test_image_reward_freezes_weights_but_preserves_image_gradients(
    image_reward_package, scorer_type, preprocess_cfg
):
    from rlinf.envs.sim.diffusion.rewards.visual.image_reward import ImageRewardBackend

    reward_cfg, external_model = image_reward_package
    reward_cfg.update(preprocess_cfg)
    if scorer_type is not None:
        reward_cfg["type"] = scorer_type
    scorer = build_refl_scorer(reward_cfg, device="cpu")
    images = torch.full((2, 3, 16, 16), 0.5, requires_grad=True)
    tokens = scorer.tokenize(["a fox", "a cat"])
    rewards = scorer(images, {"prompts": ["a fox", "a cat"]})
    torch.testing.assert_close(
        rewards,
        scorer(
            images, {"reward_input_ids": tokens[0], "reward_attention_mask": tokens[1]}
        ),
    )
    torch.testing.assert_close(rewards, scorer.score(images, *tokens))
    assert rewards.shape == (2,)
    assert tokens[0].shape == (2, preprocess_cfg.get("max_tokens", 35))
    rewards.sum().backward()
    assert images.grad is not None and images.grad.abs().sum() > 0
    assert all(
        not p.requires_grad and p.grad is None for p in external_model.parameters()
    )

    backend = ImageRewardBackend.from_config(
        {**reward_cfg, "use_gpu": False, "batch_size": 1}
    )
    scores = backend.score(
        np.full((2, 16, 16, 3), 128, dtype=np.uint8),
        [{"task_description": "a fox"}, {"task_description": "a cat"}],
    )
    expected = scorer.score(torch.full((2, 3, 16, 16), 128 / 255), *tokens).detach()
    torch.testing.assert_close(scores["image_reward"], expected)
    torch.testing.assert_close(scores["avg"], expected)
    assert not scores["image_reward"].requires_grad
    image_size = preprocess_cfg.get("image_size", 224)
    assert all(
        shape[-2:] == (image_size, image_size) for shape in external_model.image_shapes
    )


@pytest.fixture
def sd3_policy(monkeypatch):
    if isinstance(sys.modules.get("imageio"), MagicMock):
        monkeypatch.delitem(sys.modules, "imageio")
    pytest.importorskip("imageio")
    pytest.importorskip("torchvision")
    diffusers = pytest.importorskip("diffusers", minversion="0.38.0")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import (
        CLIPTextConfig,
        CLIPTextModelWithProjection,
        PreTrainedTokenizerFast,
        T5Config,
        T5EncoderModel,
    )

    from rlinf.models.diffusion.sd3 import StableDiffusion3, StableDiffusion3Config
    from rlinf.models.diffusion.sd3.utils import configure_pipeline_trainability

    torch.manual_seed(42)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    vocab = {
        word: i
        for i, word in enumerate(
            [
                "[PAD]",
                "[UNK]",
                "[BOS]",
                "[EOS]",
                "a",
                "fox",
                "cat",
            ]
        )
    }
    tokenizer_backend = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tokenizer_backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer_backend,
        pad_token="[PAD]",
        unk_token="[UNK]",
        bos_token="[BOS]",
        eos_token="[EOS]",
        model_max_length=8,
    )
    clip_config = CLIPTextConfig(
        vocab_size=len(vocab),
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        max_position_embeddings=8,
        projection_dim=16,
        pad_token_id=0,
        bos_token_id=2,
        eos_token_id=3,
    )
    transformer = diffusers.SD3Transformer2DModel(
        sample_size=8,
        patch_size=2,
        in_channels=16,
        out_channels=16,
        num_layers=1,
        attention_head_dim=8,
        num_attention_heads=2,
        joint_attention_dim=32,
        caption_projection_dim=16,
        pooled_projection_dim=32,
        pos_embed_max_size=8,
    )
    vae = diffusers.AutoencoderKL(
        down_block_types=("DownEncoderBlock2D", "DownEncoderBlock2D"),
        up_block_types=("UpDecoderBlock2D", "UpDecoderBlock2D"),
        block_out_channels=(8, 16),
        latent_channels=16,
        norm_num_groups=4,
        use_quant_conv=False,
        use_post_quant_conv=False,
        scaling_factor=1.5305,
        shift_factor=0.0609,
    )
    pipeline = diffusers.StableDiffusion3Pipeline(
        transformer=transformer,
        vae=vae,
        scheduler=diffusers.FlowMatchEulerDiscreteScheduler(shift=3.0),
        text_encoder=CLIPTextModelWithProjection(clip_config),
        tokenizer=tokenizer,
        text_encoder_2=CLIPTextModelWithProjection(clip_config),
        tokenizer_2=tokenizer,
        text_encoder_3=T5EncoderModel(
            T5Config(
                vocab_size=len(vocab),
                d_model=32,
                d_ff=32,
                d_kv=8,
                num_layers=1,
                num_heads=2,
            )
        ),
        tokenizer_3=tokenizer,
    )
    configure_pipeline_trainability(pipeline, train_transformer=True)
    config = StableDiffusion3Config(
        resolution=16,
        num_steps=4,
        max_sequence_length=8,
        rl_mode="refl",
        cfg=False,
        guidance_scale=1.0,
        train_sampler="ode",
        refl_late_fraction=0.5,
        use_lora=False,
        offload_auxiliary_modules=False,
    )
    try:
        yield StableDiffusion3(config, pipeline)
    finally:
        torch.set_num_threads(previous_threads)


@pytest.mark.parametrize("xt_source", ["rollout", "resample"])
@pytest.mark.parametrize("native_time_scale", [1000, 2000])
def test_refl_batch_sampling_preserves_gradients(
    sd3_policy, xt_source, native_time_scale
):
    from diffusers import FlowMatchEulerDiscreteScheduler

    model = sd3_policy
    model.pipeline.scheduler = FlowMatchEulerDiscreteScheduler(
        num_train_timesteps=native_time_scale
    )
    forwards = []
    decodes = []
    hook = model.transformer.register_forward_pre_hook(
        lambda module, args: forwards.append(torch.is_grad_enabled())
    )
    decode_hook = model.pipeline.vae.decoder.register_forward_pre_hook(
        lambda module, args: decodes.append(torch.is_grad_enabled())
    )
    try:
        output = model(
            forward_type=ForwardType.REFL,
            forward_inputs={"prompts": ["a fox", "a cat"]},
            xt_source=xt_source,
        )
    finally:
        hook.remove()
        decode_hook.remove()
    prefix_steps = model.config.num_steps - (xt_source == "rollout")
    assert forwards == [False] * prefix_steps + [True]
    assert decodes == [True]
    context = output["forward_inputs"]
    assert context["prompts"] == ["a fox", "a cat"]
    assert all(
        not value.requires_grad for value in context.values() if torch.is_tensor(value)
    )
    assert output["samples"].shape[:2] == (2, 3)
    output["samples"].square().mean().backward()
    grads = [p.grad for p in model.transformer.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert sum(g.abs().sum() for g in grads) > 0
    assert all(p.grad is None for p in model.pipeline.vae.parameters())


def test_sd3_pretraining_matches_flow_velocity_target(sd3_policy):
    model = sd3_policy
    model.eval()
    for module in (
        model.pipeline.vae,
        model.pipeline.text_encoder,
        model.pipeline.text_encoder_2,
        model.pipeline.text_encoder_3,
    ):
        module.eval()
    with torch.no_grad():
        for parameter in model.transformer.parameters():
            parameter.zero_()
        model.transformer.proj_out.bias.fill_(0.25)

    images = torch.zeros(1, 3, 16, 16)
    vae = model.pipeline.vae
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        with torch.no_grad():
            latents = vae.encode(images).latent_dist.sample()
            latents = (latents - vae.config.shift_factor) * vae.config.scaling_factor
            torch.randn(1)  # The logit-normal time draw precedes the image noise.
            noise = torch.randn_like(latents)
            expected = ((0.25 - (noise - latents)) ** 2).mean()
        torch.manual_seed(7)
        actual = model(
            forward_type=ForwardType.SFT,
            data={"images": images, "prompts": ["a fox"]},
        )
    torch.testing.assert_close(actual, expected)


def test_refl_config_validates_training_batches():
    from rlinf.config import validate_refl_cfg

    cfg = OmegaConf.create(
        {
            "algorithm": {"update_epoch": 1, "group_size": 1},
            "actor": {
                "global_batch_size": 64,
                "refl_samples_per_step": 512,
                "refl_data": {"type": "visual.prompt_dataset"},
            },
            "runner": {},
            "env": {"train": None},
        }
    )
    validate_refl_cfg(cfg)
    cfg.actor.refl_samples_per_step = 511
    with pytest.raises(ValueError, match="positive multiple"):
        validate_refl_cfg(cfg)
    cfg.actor.refl_samples_per_step = 512
    cfg.algorithm.update_epoch = 2
    with pytest.raises(ValueError, match="update_epoch=1"):
        validate_refl_cfg(cfg)
    cfg.algorithm.update_epoch = 1
    cfg.actor.refl_data.type = "visual.image_text_dataset"
    with pytest.raises(ValueError, match="refl_data.type=visual.prompt_dataset"):
        validate_refl_cfg(cfg)


@pytest.mark.parametrize("offload", [False, True])
def test_sd3_pretraining_auxiliary_placement_and_gradients(sd3_policy, offload):
    if Worker.torch_platform is None or not Worker.torch_platform.is_available():
        pytest.skip("An accelerator is required to verify GPU-to-CPU offloading")
    device = torch.device(Worker.torch_device_type, 0)
    model = sd3_policy.to(device)
    model.config.offload_auxiliary_modules = offload
    auxiliary = (
        model.pipeline.vae,
        model.pipeline.text_encoder,
        model.pipeline.text_encoder_2,
        model.pipeline.text_encoder_3,
    )
    placements = []
    hook = model.transformer.register_forward_pre_hook(
        lambda module, args: placements.append(
            [next(part.parameters()).device for part in auxiliary]
        )
    )
    try:
        loss = model(
            forward_type=ForwardType.SFT,
            data={"images": torch.zeros(1, 3, 16, 16), "prompts": ["a fox"]},
        )
        expected_device = torch.device("cpu") if offload else device
        assert placements == [[expected_device] * len(auxiliary)]
        assert torch.isfinite(loss) and loss > 0
        loss.backward()
        grads = [p.grad for p in model.transformer.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(grad).all() for grad in grads)
        assert sum(grad.abs().sum() for grad in grads) > 0
        assert all(p.grad is None for part in auxiliary for p in part.parameters())
    finally:
        hook.remove()
        model.to("cpu")


# Shared HTTP router worker coverage.
class _FakeHTTPRouterWorker(EmbodiedRolloutRouterWorker):
    http_config_key = "http"
    missing_urls_error = "fake URLs are required"


@pytest.fixture
def _http_router_scheduler(monkeypatch):
    def init_scheduler(worker):
        worker._rank = 0
        worker._world_size = 1
        worker._group_name = "RolloutGroup"
        worker._logger = logging.getLogger("worker-test")
        worker._stacklevel = 1

    monkeypatch.setattr(Worker, "__init__", init_scheduler)


def _http_router_cfg(only_eval=True, chunks=2, http=None):
    return OmegaConf.create(
        {
            "runner": {"only_eval": only_eval, "enable_decoupled_mode": False},
            "env": {
                "group_name": "EnvGroup",
                "eval": {
                    "total_num_envs": 4,
                    "rollout_epoch": 1,
                    "max_steps_per_rollout_epoch": 4,
                },
            },
            "rollout": {
                "pipeline_stage_num": 2,
                "model": {
                    "model_type": "fake",
                    "num_action_chunks": chunks,
                    "action_dim": 1,
                },
                "http": http or {},
            },
        }
    )


def test_embodied_router_override_and_validation(_http_router_scheduler):
    worker = _FakeHTTPRouterWorker(
        _http_router_cfg(chunks=1),
        config_rollout=OmegaConf.create(
            {"model": {"num_action_chunks": 2, "action_dim": 3}}
        ),
    )
    assert worker.model_cfg.num_action_chunks == 2
    assert worker.eval_batch_size == 2
    assert worker.n_eval_chunk_steps == 2
    with pytest.raises(ValueError, match="only_eval=True"):
        _FakeHTTPRouterWorker(_http_router_cfg(only_eval=False))


def test_embodied_router_url_config_and_transport(monkeypatch, _http_router_scheduler):
    worker = _FakeHTTPRouterWorker(
        _http_router_cfg(
            http={
                "http_timeout_s": 7.5,
                "http_max_retries": 3,
                "http_retry_backoff_s": 0.25,
            }
        )
    )
    worker._rank = 3
    worker._set_http_server_urls(["http://one", "http://two"])
    seen = []

    class Client:
        def __init__(self, url):
            seen.append(url)

    monkeypatch.setattr(http_client_module, "InferenceHTTPClient", Client)
    asyncio.run(worker.init_worker())
    assert worker.http_server_url == "http://two"
    assert worker._http_server_urls == ["http://one", "http://two"]
    assert seen == ["http://two"]
    assert (
        worker._http_timeout_s,
        worker._http_max_retries,
        worker._http_retry_backoff_s,
    ) == (7.5, 3, 0.25)
    with pytest.raises(RuntimeError, match="fake URLs are required"):
        asyncio.run(_FakeHTTPRouterWorker(_http_router_cfg()).init_worker())


def test_embodied_router_post_predict_and_merge(_http_router_scheduler):
    worker = _FakeHTTPRouterWorker(_http_router_cfg())
    calls = []

    class Client:
        def post(self, path, payload, **kwargs):
            calls.append((path, payload, kwargs))
            return {"actions": [[[1.0]]]}

    worker.http_client = Client()
    worker._post_msgpack("/actions", {"ids": torch.tensor([0])})
    assert calls[0][0] == "/actions" and calls[0][2]["msgpack"] is True
    merged = _FakeHTTPRouterWorker._merge_obs_batches(
        [
            {"obs": {"x": torch.tensor([[1]]), "t": ["a"]}},
            {
                "obs": {"x": torch.tensor([[2]]), "t": ["b"]},
                "final_obs": {},
                "eval_epoch_done": True,
            },
        ]
    )
    assert torch.equal(merged["obs"]["x"], torch.tensor([[1], [2]]))
    assert (
        merged["obs"]["t"] == ["a", "b"]
        and merged["reset"]
        and merged["eval_epoch_done"]
    )


def test_embodied_router_evaluate_preserves_channels_and_stops(
    monkeypatch, _http_router_scheduler
):
    worker = _FakeHTTPRouterWorker(_http_router_cfg())
    worker.n_eval_chunk_steps = 2
    received, sent, predicted = [], [], []
    actions = torch.tensor([[[1.0]]])

    class ReceiveResult:
        def __init__(self, payload):
            self.payload = payload

        async def async_wait(self):
            return self.payload

    def recv_from(**kwargs):
        received.append(kwargs)
        payload = {
            "obs": {"ids": torch.tensor([0])},
            "eval_epoch_done": len(received) == 2,
        }
        return ReceiveResult(kwargs["merge_fn"]([payload]))

    def predict(obs, mode):
        predicted.append((obs, mode))
        return actions, {}

    monkeypatch.setattr(worker, "recv_from", recv_from)
    monkeypatch.setattr(worker, "predict", predict)
    monkeypatch.setattr(worker, "send_to", lambda **kwargs: sent.append(kwargs))
    asyncio.run(worker.evaluate("input", "output"))
    assert len(received) == 2 and len(predicted) == len(sent) == 1
    assert received[0]["group_name"] == "EnvGroup"
    assert received[0]["channel"] == "input" and received[0]["route_key"] == 0
    assert received[0]["batch_size"] == 2
    assert predicted[0][0]["_rlinf_stage_id"] == 0
    assert sent[0]["channel"] == "output" and sent[0]["route_key"] == 0
    assert sent[0]["batch_size"] == 2
    assert torch.equal(sent[0]["data"], actions)


def test_embodied_router_grouped_transport_without_sglang():
    from rlinf.models.embodiment.sglang_adapter import (
        EndpointSpec,
        SGLangEmbodiedAdapter,
    )
    from rlinf.workers.rollout.session_server.embodied_entry import EmbodiedEntry

    class Adapter(SGLangEmbodiedAdapter):
        eval_endpoint = EndpointSpec(
            path="/actions", request_msgpack=True, response_msgpack=False
        )

        def request_groups(self, env_obs):
            return [[2], [0, 1]]

        def encode_request(self, env_obs, mode="eval", context=None):
            del mode, context
            return {"ids": env_obs["ids"]}, {"ids": env_obs["ids"]}

        def decode_response(self, response, state, mode="eval"):
            del response, mode
            return state["ids"].float().view(-1, 1, 1), {"ids": state["ids"]}

    calls = []

    class FakeClient:
        async def async_post(self, path, payload, **kwargs):
            del kwargs
            assert path == "/actions"
            calls.append(payload["ids"].tolist())
            return {}

    client = FakeClient()
    entry = EmbodiedEntry(
        _http_router_cfg(),
        rank=0,
        select_backend_client=lambda routing_key: client,
        backend_client_count=lambda: 1,
        has_router=lambda: False,
        get_min_loaded_version=lambda: 0,
        record_forward=lambda elapsed_s, num_requests: None,
        only_eval=True,
        adapter=Adapter(),
    )
    actions, info = asyncio.run(
        entry.predict({"ids": torch.tensor([0, 1, 2])}, mode="eval")
    )
    assert calls == [[2], [0, 1]]
    assert actions[:, 0, 0].tolist() == [0.0, 1.0, 2.0]
    assert info["ids"].tolist() == [0, 1, 2]


def _build_tiny_gr00t_n1d7_sft_model(parameter_dtype):
    """Build a minimal GR00T-N1.7 model with the real upstream action head."""
    config_module = pytest.importorskip("gr00t.configs.model.gr00t_n1d7")
    pytest.importorskip("gr00t.model.gr00t_n1d7.gr00t_n1d7")
    pytest.importorskip("gr00t.model.gr00t_n1d7.processing_gr00t_n1d7")
    from transformers.feature_extraction_utils import BatchFeature

    from rlinf.models.embodiment.gr00t.gr00t_n1d7.gr00t_action_model import (
        FlowMatchingActionHeadForRLActionPrediction,
        GR00T_N1_7_ForRLActionPrediction,
    )

    config = config_module.Gr00tN1d7Config(
        backbone_embedding_dim=16,
        hidden_size=16,
        input_embedding_dim=16,
        max_state_dim=8,
        max_action_dim=8,
        action_dim=4,
        action_horizon=3,
        max_num_embodiments=1,
        state_history_length=1,
        state_dropout_prob=0.0,
        tune_projector=True,
        tune_diffusion_model=True,
        tune_vlln=True,
        add_pos_embed=False,
        use_alternate_vl_dit=False,
        vl_self_attention_cfg={"num_layers": 0},
        num_timestep_buckets=8,
        diffusion_model_cfg={
            "num_layers": 1,
            "num_attention_heads": 2,
            "attention_head_dim": 8,
            "output_dim": 16,
            "norm_type": "ada_norm",
            "dropout": 0.0,
            "final_dropout": False,
            "positional_embeddings": None,
            "interleave_self_attention": False,
        },
    )

    # Replace only the external pretrained backbone; run the real upstream head.
    class Backbone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = torch.nn.Linear(16, 16)

        def prepare_input(self, inputs):
            return BatchFeature(
                {
                    "backbone_features": inputs["backbone_features"],
                    "backbone_attention_mask": inputs["attention_mask"],
                }
            )

        def forward(self, inputs):
            return BatchFeature(
                {
                    "backbone_features": self.projection(inputs.backbone_features),
                    "backbone_attention_mask": inputs.backbone_attention_mask,
                }
            )

    model = GR00T_N1_7_ForRLActionPrediction.__new__(GR00T_N1_7_ForRLActionPrediction)
    torch.nn.Module.__init__(model)
    model.register_parameter(
        "_dtype_anchor",
        torch.nn.Parameter(torch.zeros((), dtype=parameter_dtype), requires_grad=False),
    )
    model.config = config
    model.backbone = Backbone()
    rl_head_config = OmegaConf.create({"add_value_head": False})
    OmegaConf.set_struct(rl_head_config, True)
    OmegaConf.set_readonly(rl_head_config, True)
    model.action_head = FlowMatchingActionHeadForRLActionPrediction(
        config, rl_head_config, output_action_chunks=3
    ).float()
    model.train()
    return model


@pytest.mark.parametrize("parameter_dtype", [torch.float32, torch.bfloat16])
def test_gr00t_sft_loss(monkeypatch, parameter_dtype):
    """SFT dispatch must preserve the upstream FM objective and gradient path."""
    if isinstance(sys.modules.get("imageio"), MagicMock):
        monkeypatch.delitem(sys.modules, "imageio")
    pytest.importorskip("imageio")
    upstream = pytest.importorskip("gr00t.model.gr00t_n1d7.gr00t_n1d7")

    from rlinf.models.embodiment.base_policy import ForwardType

    model = _build_tiny_gr00t_n1d7_sft_model(parameter_dtype)
    assert model.dtype == parameter_dtype
    mask = torch.zeros(2, 3, 8)
    mask[:, :, :4] = 1
    mask[1, -1] = 0
    inputs = {
        "backbone_features": torch.randn(2, 5, 16),
        "attention_mask": torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 0]]),
        "state": torch.randn(2, 1, 8),
        "action": torch.randn(2, 3, 8),
        "action_mask": mask,
        "embodiment_id": torch.zeros(2, dtype=torch.long),
    }

    torch.manual_seed(19)
    result = model(forward_type=ForwardType.SFT, data={"inputs": inputs})
    loss = result["loss"]
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()
    gradients = {
        name: parameter.grad.clone()
        for name, parameter in model.named_parameters()
        if parameter.grad is not None
    }
    assert gradients["backbone.projection.weight"].abs().sum() > 0
    assert any("action_decoder" in name for name in gradients)
    assert not any("value_head" in name for name, _ in model.named_parameters())

    model.zero_grad(set_to_none=True)
    backbone_inputs = model.backbone.prepare_input(inputs)
    action_inputs = model.action_head.prepare_input(inputs)
    backbone_outputs = model.backbone(backbone_inputs)
    torch.manual_seed(19)
    expected = upstream.Gr00tN1d7ActionHead.forward(
        model.action_head, backbone_outputs, action_inputs
    )["loss"]
    torch.testing.assert_close(loss.detach(), expected.detach(), rtol=0, atol=0)
    expected.backward()
    for name, parameter in model.named_parameters():
        if name in gradients:
            torch.testing.assert_close(parameter.grad, gradients[name], rtol=0, atol=0)


def test_gr00t_sft_frozen_backbone_skips_gradients(monkeypatch):
    """Frozen backbone flag must suppress backbone autograd during SFT."""
    if isinstance(sys.modules.get("imageio"), MagicMock):
        monkeypatch.delitem(sys.modules, "imageio")
    pytest.importorskip("imageio")

    from rlinf.models.embodiment.base_policy import ForwardType

    model = _build_tiny_gr00t_n1d7_sft_model(torch.float32)
    model._backbone_frozen = True
    mask = torch.ones(2, 3, 8)
    inputs = {
        "backbone_features": torch.randn(2, 5, 16),
        "attention_mask": torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 0]]),
        "state": torch.randn(2, 1, 8),
        "action": torch.randn(2, 3, 8),
        "action_mask": mask,
        "embodiment_id": torch.zeros(2, dtype=torch.long),
    }

    result = model(forward_type=ForwardType.SFT, data={"inputs": inputs})
    result["loss"].backward()

    assert model.backbone.projection.weight.grad is None
    assert model.backbone.projection.bias.grad is None
    assert any(
        "action_decoder" in name
        and param.grad is not None
        and param.grad.abs().sum() > 0
        for name, param in model.named_parameters()
    )


def test_gr00t_sft_logits():
    """Trimming unused language logits preserves backbone features and gradients."""
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Qwen3VLForConditionalGeneration"):
        pytest.skip("Qwen3-VL requires transformers>=4.57")
    from rlinf.models.embodiment.gr00t.gr00t_n1d7 import _limit_sft_logits

    config = transformers.Qwen3VLConfig(
        text_config={
            "vocab_size": 32,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "rope_scaling": {"rope_type": "default", "mrope_section": [1, 1, 2]},
        },
        vision_config={
            "depth": 1,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_heads": 2,
            "out_hidden_size": 16,
            "num_position_embeddings": 16,
            "deepstack_visual_indexes": [],
        },
    )
    model = transformers.Qwen3VLForConditionalGeneration(config).eval()
    inputs = {
        "input_ids": torch.tensor([[1, 2, 3, 4]]),
        "position_ids": torch.arange(4).view(1, 1, 4).expand(3, 1, 4),
        "output_hidden_states": True,
        "use_cache": False,
    }
    reference = model(**inputs)
    assert reference.logits.shape == (1, 4, 32)
    weights = torch.arange(1, 17, dtype=torch.float32)
    (reference.hidden_states[-1] * weights).square().mean().backward()
    gradients = {
        name: parameter.grad.clone()
        for name, parameter in model.named_parameters()
        if parameter.grad is not None
    }
    assert gradients
    assert "lm_head.weight" not in gradients

    model.zero_grad(set_to_none=True)
    hook = model.register_forward_pre_hook(_limit_sft_logits, with_kwargs=True)
    limited = model(**inputs)
    assert limited.logits.shape == (1, 1, 32)
    torch.testing.assert_close(
        limited.hidden_states[-1], reference.hidden_states[-1], rtol=0, atol=0
    )
    (limited.hidden_states[-1] * weights).square().mean().backward()
    for name, parameter in model.named_parameters():
        if name in gradients:
            torch.testing.assert_close(parameter.grad, gradients[name], rtol=0, atol=0)
    hook.remove()
    assert model(**inputs).logits.shape == reference.logits.shape


@pytest.fixture
def gr00t_libero_parquet(tmp_path, monkeypatch):
    import json
    from io import BytesIO

    pd = pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    image_module = pytest.importorskip("PIL.Image")
    if isinstance(sys.modules.get("imageio"), MagicMock):
        monkeypatch.delitem(sys.modules, "imageio")
    pytest.importorskip("gr00t.data.dataset.sharded_single_step_dataset")

    meta = tmp_path / "meta"
    meta.mkdir()
    data = tmp_path / "data/chunk-000"
    data.mkdir(parents=True)
    info = {
        "chunks_size": 1000,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
    }
    (meta / "info.json").write_text(json.dumps(info))
    (meta / "tasks.jsonl").write_text('{"task_index": 0, "task": "pick up bowl"}\n')
    (meta / "stats.json").write_text("{}")
    (meta / "modality.json").write_text(
        json.dumps(
            {
                "state": {"x": {"start": 0, "end": 1, "original_key": "state"}},
                "action": {"x": {"start": 0, "end": 1, "original_key": "actions"}},
                "annotation": {
                    "human.action.task_description": {"original_key": "task_index"}
                },
            }
        )
    )
    encoded = BytesIO()
    image_module.new("RGB", (2, 2), (10, 20, 30)).save(encoded, format="PNG")
    image = {"bytes": encoded.getvalue(), "path": None}
    episodes = []
    for index, length in enumerate((18, 21, 26)):
        state = np.arange(length * 8, dtype=np.float32).reshape(length, 8)
        action = np.arange(length * 7, dtype=np.float32).reshape(length, 7)
        action[:, -1] = np.where(np.arange(length) % 2, 1, -1)
        pd.DataFrame(
            {
                "state": list(state),
                "actions": list(action),
                "image": [image] * length,
                "wrist_image": [image] * length,
                "task_index": np.zeros(length, dtype=np.int64),
            }
        ).to_parquet(data / f"episode_{index:06d}.parquet")
        episodes.append(
            {"episode_index": index, "length": length, "tasks": ["pick up bowl"]}
        )
    (meta / "episodes.jsonl").write_text(
        "".join(json.dumps(episode) + "\n" for episode in episodes)
    )
    return tmp_path


def test_gr00t_libero_stats(gr00t_libero_parquet):
    from rlinf.data.datasets.gr00t.libero import LiberoEpisodeLoader

    reader = LiberoEpisodeLoader(gr00t_libero_parquet, ["pick up bowl"])
    frames = [reader[index] for index in range(len(reader.episodes))]
    cache_base = gr00t_libero_parquet / "cache/statistics.json"
    cache = reader.prepare_statistics(cache_base)
    statistics = reader.load_statistics(cache)
    assert frames[0]["state.gripper"].iloc[0].shape == (2,)
    np.testing.assert_array_equal(
        np.concatenate(frames[0]["action.gripper"].tolist()),
        np.tile([1.0, 0.0], 9),
    )
    np.testing.assert_array_equal(frames[0]["video.image"].iloc[0][0, 0], [10, 20, 30])
    for modality in ("state", "action"):
        for key, stats in statistics[modality].items():
            values = np.concatenate(
                [np.stack(frame[f"{modality}.{key}"]) for frame in frames]
            )
            np.testing.assert_allclose(stats["mean"], values.mean(axis=0))
            np.testing.assert_allclose(stats["std"], values.std(axis=0))
            np.testing.assert_allclose(stats["q01"], np.quantile(values, 0.01, axis=0))
            np.testing.assert_allclose(stats["q99"], np.quantile(values, 0.99, axis=0))
    modified_at = cache.stat().st_mtime_ns
    reader.prepare_statistics(cache_base)
    assert cache.stat().st_mtime_ns == modified_at


def test_gr00t_libero_statistics_isolated(gr00t_libero_parquet):
    import json
    import shutil

    from rlinf.data.datasets.gr00t.libero import LiberoEpisodeLoader

    other_path = gr00t_libero_parquet.with_name(gr00t_libero_parquet.name + "_other")
    shutil.copytree(gr00t_libero_parquet, other_path)
    episodes_path = other_path / "meta/episodes.jsonl"
    episodes = [json.loads(line) for line in episodes_path.read_text().splitlines()]
    episodes[0]["tasks"] = ["other task"]
    episodes_path.write_text("".join(json.dumps(row) + "\n" for row in episodes))

    readers = [
        LiberoEpisodeLoader(gr00t_libero_parquet, None),
        LiberoEpisodeLoader(other_path, None),
        LiberoEpisodeLoader(other_path, ["pick up bowl"]),
    ]
    cache_base = gr00t_libero_parquet / "cache/statistics.json"
    caches = [reader.prepare_statistics(cache_base) for reader in readers]
    assert len(set(caches)) == len(readers)
    for reader, cache in zip(readers, caches, strict=True):
        assert reader.load_statistics(cache) == reader.compute_statistics()


@pytest.mark.parametrize("seed,sampling_rate", [(0, 1.0), (19, 1.0), (0, 0.5)])
def test_gr00t_libero_shards(gr00t_libero_parquet, seed, sampling_rate):
    from gr00t.data.dataset.sharded_single_step_dataset import ShardedSingleStepDataset
    from gr00t.data.types import EmbodimentTag, ModalityConfig

    from rlinf.data.datasets.gr00t.libero import (
        LiberoEpisodeLoader,
        LiberoParquetDataset,
    )

    modality_configs = {
        "state": ModalityConfig(delta_indices=[0], modality_keys=["x"]),
        "action": ModalityConfig(delta_indices=list(range(16)), modality_keys=["x"]),
        "language": ModalityConfig(
            delta_indices=[0],
            modality_keys=["annotation.human.action.task_description"],
        ),
    }
    options = {
        "embodiment_tag": EmbodimentTag.NEW_EMBODIMENT,
        "modality_configs": modality_configs,
        "shard_size": 8,
        "episode_sampling_rate": sampling_rate,
        "seed": seed,
    }
    dataset = LiberoParquetDataset(
        LiberoEpisodeLoader(gr00t_libero_parquet, None), statistics={}, **options
    )
    upstream = ShardedSingleStepDataset(gr00t_libero_parquet, **options)
    assert len(dataset) == len(upstream)
    dataset.set_processor(lambda messages: messages[0]["content"])
    upstream.set_processor(lambda messages: messages[0]["content"])
    for shard_index in range(len(dataset)):
        actual = dataset.get_shard(shard_index)
        expected = upstream.get_shard(shard_index)
        assert len(actual) == dataset.get_shard_length(shard_index)
        assert len(actual) == len(expected)
        for sample, reference in zip(actual, expected):
            assert sample.text == reference.text
            np.testing.assert_array_equal(sample.states["x"], reference.states["x"])
            np.testing.assert_array_equal(sample.actions["x"], reference.actions["x"])


def test_gr00t_libero_no_complete_chunks(gr00t_libero_parquet):
    from gr00t.data.types import EmbodimentTag, ModalityConfig

    from rlinf.data.datasets.gr00t.libero import (
        LiberoEpisodeLoader,
        LiberoParquetDataset,
    )

    reader = LiberoEpisodeLoader(gr00t_libero_parquet, None)
    horizon = max(reader.episode_lengths) + 1
    dataset = LiberoParquetDataset(
        reader,
        EmbodimentTag.NEW_EMBODIMENT,
        {
            "action": ModalityConfig(
                delta_indices=list(range(horizon)), modality_keys=["x"]
            )
        },
        statistics={},
    )

    assert len(dataset) == 0


@pytest.fixture
def gr00t_sft_config(gr00t_libero_parquet, monkeypatch):
    processing = pytest.importorskip("gr00t.model.gr00t_n1d7.processing_gr00t_n1d7")
    from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS

    from rlinf.data.datasets.gr00t.libero import LiberoEpisodeLoader

    monkeypatch.setattr(
        processing,
        "build_processor",
        lambda *args, **kwargs: SimpleNamespace(tokenizer=SimpleNamespace()),
    )
    statistics = LiberoEpisodeLoader(gr00t_libero_parquet, None).compute_statistics()
    statistics["state"]["x"]["mean"] = [-99.0]
    processor = processing.Gr00tN1d7Processor(
        statistics={"libero_sim": statistics},
        modality_configs={"libero_sim": MODALITY_CONFIGS["libero_sim"]},
        image_target_size=[256, 256],
        image_crop_size=[224, 224],
    )
    model_path = gr00t_libero_parquet / "initial"
    model_path.mkdir()
    processor.save_pretrained(model_path)
    return OmegaConf.create(
        {
            "runner": {"max_steps": 1, "max_epochs": -1},
            "actor": {
                "model": {
                    "embodiment_tag": "libero_sim",
                    "model_path": str(model_path),
                },
                "seed": 0,
                "micro_batch_size": 1,
            },
            "data": {
                "format": "physical_libero",
                "statistics_path": str(gr00t_libero_parquet / "statistics.json"),
                "num_workers": 0,
                "num_shards_per_epoch": 1,
            },
        }
    )


def test_gr00t_libero_rejects_empty_mixture_source(
    gr00t_libero_parquet, gr00t_sft_config, tmp_path
):
    import json
    import shutil

    import pandas as pd

    from rlinf.data.datasets.gr00t import build_gr00t_sft_dataloader

    empty = tmp_path / "too-short"
    shutil.copytree(gr00t_libero_parquet / "meta", empty / "meta")
    episode = empty / "data/chunk-000/episode_000000.parquet"
    episode.parent.mkdir(parents=True)
    pd.read_parquet(gr00t_libero_parquet / episode.relative_to(empty)).iloc[
        :2
    ].to_parquet(episode)
    (empty / "meta/episodes.jsonl").write_text(
        json.dumps({"episode_index": 0, "length": 2, "tasks": ["pick up bowl"]}) + "\n"
    )
    with pytest.raises(ValueError, match=r"too-short has no valid action chunks"):
        build_gr00t_sft_dataloader(
            gr00t_sft_config, 1, 0, [str(gr00t_libero_parquet), str(empty)]
        )


def test_gr00t_sft_metadata(gr00t_libero_parquet, gr00t_sft_config):
    import json

    from gr00t.configs.model.gr00t_n1d7 import Gr00tN1d7Config

    from rlinf.data.datasets.gr00t import build_gr00t_sft_dataloader
    from rlinf.data.datasets.gr00t.libero import LiberoEpisodeLoader
    from rlinf.models.embodiment.gr00t.gr00t_n1d7.gr00t_action_model import (
        GR00T_N1_7_ForRLActionPrediction,
    )

    loader, _ = build_gr00t_sft_dataloader(
        gr00t_sft_config, 1, 0, [str(gr00t_libero_parquet)]
    )
    policy = GR00T_N1_7_ForRLActionPrediction.__new__(GR00T_N1_7_ForRLActionPrediction)
    torch.nn.Module.__init__(policy)
    policy.config = Gr00tN1d7Config(action_horizon=16, max_action_dim=7)
    output = gr00t_libero_parquet / "checkpoint"
    output.mkdir()
    policy.save_sft_checkpoint_metadata(str(output))
    loader.save_sft_checkpoint_metadata(str(output))
    statistics = json.loads((output / "statistics.json").read_text())
    expected = LiberoEpisodeLoader(gr00t_libero_parquet, None).compute_statistics()
    assert (
        statistics["libero_sim"]["state"]["x"]["mean"] == expected["state"]["x"]["mean"]
    )
    assert (output / "processor_config.json").is_file()
    assert (output / "embodiment_id.json").is_file()
    restored = Gr00tN1d7Config.from_pretrained(output)
    assert restored.action_horizon == 16
    assert restored.max_action_dim == 7


def test_gr00t_sft_processor_keeps_canonical_model_name_with_local_backbone(
    gr00t_libero_parquet, gr00t_sft_config, tmp_path, monkeypatch
):
    import json

    processing = pytest.importorskip("gr00t.model.gr00t_n1d7.processing_gr00t_n1d7")
    from transformers import Qwen3VLProcessor

    from rlinf.data.datasets.gr00t import build_gr00t_sft_dataloader

    backbone_dir = tmp_path / "local-cosmos"
    backbone_dir.mkdir()
    gr00t_sft_config.actor.model.backbone_model_path = str(backbone_dir)

    seen_calls = []

    def fake_qwen3_from_pretrained(model_name, *args, **kwargs):
        seen_calls.append((model_name, kwargs.get("local_files_only")))
        return SimpleNamespace(tokenizer=SimpleNamespace())

    monkeypatch.setattr(Qwen3VLProcessor, "from_pretrained", fake_qwen3_from_pretrained)
    monkeypatch.setattr(
        processing,
        "build_processor",
        lambda model_name, *args, **kwargs: Qwen3VLProcessor.from_pretrained(
            model_name, *args, **kwargs
        ),
    )

    loader, _ = build_gr00t_sft_dataloader(
        gr00t_sft_config, 1, 0, [str(gr00t_libero_parquet)]
    )
    assert seen_calls and set(seen_calls) == {(str(backbone_dir.resolve()), True)}
    assert loader.dataset.processor.model_name == "nvidia/Cosmos-Reason2-2B"

    output = tmp_path / "checkpoint"
    output.mkdir()
    loader.save_sft_checkpoint_metadata(str(output))
    saved_cfg = json.loads((output / "processor_config.json").read_text())
    assert saved_cfg["processor_kwargs"]["model_name"] == "nvidia/Cosmos-Reason2-2B"


def test_gr00t_n1d7_resolve_sft_checkpoint(tmp_path):
    from rlinf.models.embodiment.gr00t.gr00t_n1d7 import _resolve_sft_checkpoint

    base_dir = tmp_path / "base"
    base_dir.mkdir()
    (base_dir / "model.safetensors").write_bytes(b"stub")
    assert _resolve_sft_checkpoint(base_dir) is None

    step_dir = tmp_path / "global_step_3000"
    actor_dir = step_dir / "actor"
    weights = actor_dir / "model_state_dict" / "full_weights.pt"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"stub")

    assert _resolve_sft_checkpoint(step_dir) == (actor_dir, weights)
    assert _resolve_sft_checkpoint(actor_dir) == (actor_dir, weights)


def test_gr00t_sft_load_state_dict_allows_rl_heads(tmp_path):
    from rlinf.models.embodiment.gr00t.gr00t_n1d7 import _load_sft_state_dict

    class _DummyActionHead(torch.nn.Module):
        def __init__(self, *, add_value_head: bool, add_reinflow_net: bool):
            super().__init__()
            self.proj = torch.nn.Linear(4, 4)
            if add_value_head:
                self.value_head = torch.nn.Linear(4, 1)
            if add_reinflow_net:
                self.reinflow_explore_noise_net = torch.nn.Linear(4, 4)

    class _DummyModel(torch.nn.Module):
        def __init__(
            self, *, add_value_head: bool = False, add_reinflow_net: bool = False
        ):
            super().__init__()
            self.backbone = torch.nn.Linear(4, 4)
            self.action_head = _DummyActionHead(
                add_value_head=add_value_head,
                add_reinflow_net=add_reinflow_net,
            )

    sft_model = _DummyModel()
    with torch.no_grad():
        sft_model.backbone.weight.fill_(1.5)
        sft_model.action_head.proj.weight.fill_(-0.75)

    weights_path = tmp_path / "full_weights.pt"
    torch.save(sft_model.state_dict(), weights_path)

    # Eval (no RL heads) loads cleanly.
    eval_model = _DummyModel()
    _load_sft_state_dict(
        eval_model,
        weights_path,
        OmegaConf.create({"add_value_head": False, "noise_method": "flow_sde"}),
    )
    assert torch.equal(eval_model.backbone.weight, sft_model.backbone.weight)

    # PPO post-training (add_value_head=True) allows missing value_head keys.
    ppo_model = _DummyModel(add_value_head=True)
    _load_sft_state_dict(
        ppo_model,
        weights_path,
        OmegaConf.create({"add_value_head": True, "noise_method": "flow_sde"}),
    )
    assert torch.equal(ppo_model.backbone.weight, sft_model.backbone.weight)
    assert torch.equal(
        ppo_model.action_head.proj.weight, sft_model.action_head.proj.weight
    )

    # ReinFlow post-training allows missing value_head and reinflow_explore_noise_net keys.
    reinflow_model = _DummyModel(add_value_head=True, add_reinflow_net=True)
    _load_sft_state_dict(
        reinflow_model,
        weights_path,
        OmegaConf.create({"add_value_head": True, "noise_method": "reinflow"}),
    )
    assert torch.equal(reinflow_model.backbone.weight, sft_model.backbone.weight)

    # Missing value_head is rejected when add_value_head=False.
    with pytest.raises(RuntimeError, match="Incompatible GR00T SFT checkpoint"):
        _load_sft_state_dict(
            ppo_model,
            weights_path,
            OmegaConf.create({"add_value_head": False, "noise_method": "flow_sde"}),
        )

    # Missing core SFT keys are rejected even when RL heads are enabled.
    incomplete_state = {
        k: v for k, v in sft_model.state_dict().items() if not k.startswith("backbone.")
    }
    incomplete_path = tmp_path / "incomplete.pt"
    torch.save(incomplete_state, incomplete_path)
    with pytest.raises(RuntimeError, match="Incompatible GR00T SFT checkpoint"):
        _load_sft_state_dict(
            ppo_model,
            incomplete_path,
            OmegaConf.create({"add_value_head": True, "noise_method": "flow_sde"}),
        )

    # Unexpected keys in the checkpoint are rejected.
    unexpected_state = dict(sft_model.state_dict())
    unexpected_state["unexpected.weight"] = torch.zeros(1)
    unexpected_path = tmp_path / "unexpected.pt"
    torch.save(unexpected_state, unexpected_path)
    with pytest.raises(RuntimeError, match="Incompatible GR00T SFT checkpoint"):
        _load_sft_state_dict(
            ppo_model,
            unexpected_path,
            OmegaConf.create({"add_value_head": True, "noise_method": "flow_sde"}),
        )


def test_rollout_model_path_inherits_from_actor():
    from rlinf.config import validate_rollout_cfg

    algorithm_cfg = OmegaConf.create({"importance_sampling_fix": False})
    actor_cfg = OmegaConf.create({"model": {"model_path": "/checkpoints/actor"}})

    inherited = OmegaConf.create(
        {
            "model": {"model_type": "qwen2.5"},
            "rollout_backend": "sglang",
            "return_logprobs": False,
            "sglang": {},
        }
    )
    validate_rollout_cfg(inherited, algorithm_cfg, actor_cfg)
    assert inherited.model.model_path == "/checkpoints/actor"

    explicit = OmegaConf.create(
        {
            "model": {"model_type": "qwen2.5", "model_path": "/checkpoints/rollout"},
            "rollout_backend": "sglang",
            "return_logprobs": False,
            "sglang": {},
        }
    )
    validate_rollout_cfg(explicit, algorithm_cfg, actor_cfg)
    assert explicit.model.model_path == "/checkpoints/rollout"

    missing = OmegaConf.create(
        {
            "model": {"model_type": "qwen2.5", "model_path": None},
            "rollout_backend": "sglang",
            "return_logprobs": False,
            "sglang": {},
        }
    )
    with pytest.raises(AssertionError, match="rollout.model.model_path"):
        validate_rollout_cfg(missing, algorithm_cfg, None)


def test_embodied_rollout_model_path_inherits_from_actor():
    from rlinf.config import _inherit_rollout_model_path

    cfg = OmegaConf.create(
        {
            "actor": {"model": {"model_path": "/checkpoints/openvla"}},
            "rollout": {"model": {"precision": "bf16"}},
        }
    )
    _inherit_rollout_model_path(cfg.rollout, cfg.actor)
    assert cfg.rollout.model.model_path == "/checkpoints/openvla"

    cfg_none = OmegaConf.create(
        {
            "actor": {"model": {"model_path": "/checkpoints/openvla"}},
            "rollout": {"model": {"model_path": None, "precision": "bf16"}},
        }
    )
    _inherit_rollout_model_path(cfg_none.rollout, cfg_none.actor)
    assert cfg_none.rollout.model.model_path == "/checkpoints/openvla"

    cfg_override = OmegaConf.create(
        {
            "actor": {"model": {"model_path": "/checkpoints/openvla"}},
            "rollout": {"model": {"model_path": "/checkpoints/custom-rollout"}},
        }
    )
    _inherit_rollout_model_path(cfg_override.rollout, cfg_override.actor)
    assert cfg_override.rollout.model.model_path == "/checkpoints/custom-rollout"

    cfg_no_rollout_model = OmegaConf.create(
        {
            "actor": {"model": {"model_path": "/checkpoints/openvla"}},
            "rollout": {"rollout_backend": "huggingface"},
        }
    )
    _inherit_rollout_model_path(
        cfg_no_rollout_model.rollout, cfg_no_rollout_model.actor
    )
    assert cfg_no_rollout_model.rollout.model.model_path == "/checkpoints/openvla"


def test_resolve_model_path_distinguishes_local_paths_and_hf_repo_ids(
    tmp_path, monkeypatch
):
    from rlinf.models import is_hf_repo_id, resolve_model_path

    # Existing relative directory matching owner/repo shape must stay local.
    existing_rel = tmp_path / "local_org" / "local_repo"
    existing_rel.mkdir(parents=True)
    monkeypatch.chdir(tmp_path)

    with patch("huggingface_hub.snapshot_download") as mock_download:
        for local_path in (
            "local_org/local_repo",
            "/path/to/model/openvla-7b",
            "./org/repo",
            "../org/repo",
            "~/org/repo",
            "checkpoints/full_weights.pt",
            "a/b/c",
            "gs://openpi-assets/checkpoints/pi05_base",
            "",
        ):
            assert not is_hf_repo_id(local_path), local_path
            assert resolve_model_path(local_path) == local_path
        mock_download.assert_not_called()

    # Valid Hugging Face repo IDs (including dots) resolve via snapshot_download.
    cached_dir = str(tmp_path / "hf_cache" / "snapshot")
    with patch(
        "huggingface_hub.snapshot_download", return_value=cached_dir
    ) as mock_download:
        for repo_id in (
            "gen-robot/openvla-7b-rlvla-warmup",
            "RLinf/RLinf-Pi0.5-LIBERO-SFT",
        ):
            assert is_hf_repo_id(repo_id), repo_id
            assert resolve_model_path(repo_id) == cached_dir
            mock_download.assert_called_with(repo_id=repo_id)

    with patch("huggingface_hub.snapshot_download", side_effect=OSError("offline")):
        with pytest.raises(RuntimeError, match="HF_ENDPOINT"):
            resolve_model_path("RLinf/unreachable-repo")


def test_get_model_resolves_hf_model_and_lora_paths_without_mutating_cfg(
    tmp_path, monkeypatch
):
    import rlinf.models as models_mod

    seen_model_paths: list[str] = []

    def _dummy_builder(cfg, torch_dtype):
        seen_model_paths.append(cfg.model_path)
        return torch.nn.Linear(4, 4)

    monkeypatch.setitem(models_mod._MODEL_REGISTRY, "_test_hf_dummy", _dummy_builder)

    base_dir = str(tmp_path / "base_snapshot")
    lora_dir = str(tmp_path / "lora_snapshot")

    def _fake_snapshot_download(repo_id: str) -> str:
        return {
            "RLinf/test-base": base_dir,
            "RLinf/test-lora": lora_dir,
        }[repo_id]

    cfg = OmegaConf.create(
        {
            "model_type": "_test_hf_dummy",
            "model_path": "RLinf/test-base",
            "precision": "fp32",
            "load_to_device": False,
            "is_lora": True,
            "lora_path": "RLinf/test-lora",
        }
    )

    fake_peft_cls = MagicMock()
    fake_peft_cls.from_pretrained.side_effect = lambda model, path, **kwargs: (
        model,
        path,
        kwargs,
    )
    fake_peft_mod = ModuleType("peft")
    fake_peft_mod.LoraConfig = MagicMock()
    fake_peft_mod.PeftModel = fake_peft_cls
    fake_peft_mod.get_peft_model = MagicMock()
    fake_peft_mod.inject_adapter_in_model = MagicMock()
    monkeypatch.setitem(sys.modules, "peft", fake_peft_mod)

    with patch(
        "huggingface_hub.snapshot_download", side_effect=_fake_snapshot_download
    ):
        result = get_model(cfg)

    assert seen_model_paths == [base_dir]
    assert result[1] == lora_dir
    assert result[2] == {"is_trainable": True}
    # Caller's config remains unmutated.
    assert cfg.model_path == "RLinf/test-base"
    assert cfg.lora_path == "RLinf/test-lora"


def test_embodied_preset_configs_compose_cleanly():
    from hydra import compose, initialize_config_dir

    from rlinf.models import is_hf_repo_id

    cfg_dir = str(Path("examples/embodiment/config").resolve())
    quickstarts = (
        "maniskill_ppo_openvla_quickstart",
        "maniskill_ppo_openvlaoft_quickstart",
        "libero_spatial_ppo_openpi_quickstart",
    )
    ppo_configs = (
        *quickstarts,
        "maniskill_ppo_openvla",
        "maniskill_ppo_openvlaoft",
        "libero_spatial_ppo_openpi",
        "libero_spatial_ppo_openpi_pi05",
    )
    grpo_configs = (
        "libero_spatial_grpo_openpi",
        "libero_spatial_grpo_openpi_pi05",
        "libero_spatial_grpo_openvlaoft",
    )

    with initialize_config_dir(config_dir=cfg_dir, version_base="1.1"):
        for name in ppo_configs:
            cfg = compose(config_name=name)
            assert cfg.runner.task_type == "embodied"
            assert cfg.algorithm.adv_type == "gae"
            assert cfg.algorithm.loss_type == "actor_critic"
            assert (
                cfg.actor.fsdp_config.mixed_precision.param_dtype
                == cfg.actor.model.precision
            )
            assert cfg.rollout.model.precision == cfg.actor.model.precision

        for name in grpo_configs:
            cfg = compose(config_name=name)
            assert cfg.runner.task_type == "embodied"
            assert cfg.algorithm.adv_type == "grpo"
            assert cfg.algorithm.loss_type == "actor"
            assert cfg.algorithm.group_size == 8

        for name in quickstarts:
            cfg = compose(config_name=name)
            assert dict(cfg.cluster.component_placement) == {"actor,env,rollout": "all"}
            assert is_hf_repo_id(cfg.actor.model.model_path), cfg.actor.model.model_path

        # Custom placement recipes must not inherit stray collocated keys.
        for name in ("maniskill_ppo_openvla", "maniskill_ppo_openvlaoft"):
            cfg = compose(config_name=name)
            assert dict(cfg.cluster.component_placement) == {
                "actor": "0-7",
                "env": "0-3",
                "rollout": "4-7",
            }

        # CLI overrides still compose cleanly over presets.
        overridden = compose(
            config_name="maniskill_ppo_openvla_quickstart",
            overrides=[
                "actor.model.model_path=/local/ckpt",
                "runner.max_epochs=5",
            ],
        )
        assert overridden.actor.model.model_path == "/local/ckpt"
        assert overridden.runner.max_epochs == 5


def test_prefix_rollout_keeps_realworld_on_existing_rlt_route():
    from rlinf.algorithms.prefix_off_policy.route import build_prefix_route

    cfg = OmegaConf.create(
        {"runner": {}, "algorithm": {}, "env": {"train": {"env_type": "real"}}}
    )
    with pytest.raises(ValueError, match="real-world tasks retain the existing rlt_ac"):
        build_prefix_route(cfg)


def test_prefix_rollout_preserves_steam_sources_and_epoch_resets():
    from rlinf.algorithms.prefix_off_policy.rollout import PrefixRolloutRuntime
    from rlinf.algorithms.rlt.rlt_steam_critical_phase_gate import SteamRoutingGate
    from rlinf.data.schema.embodied_types import ActionPayload
    from rlinf.workers.rollout.hf.huggingface_worker import MultiStepRolloutWorker

    policy = PrefixPolicy(
        prefix_dim=8,
        proprio_dim=3,
        action_dim=7,
        num_action_chunks=4,
        ref_num_action_chunks=4,
        actor_head_cfg={"name": "fixed_std_mlp", "hidden_dims": [8]},
        critic_head_cfg={"name": "multi_q_mlp", "hidden_dims": [8]},
    )
    gate = SteamRoutingGate(_FakeSteamCritic(), _steam_gate_cfg())
    rollout = object.__new__(MultiStepRolloutWorker)
    rollout.version = 0
    rollout.policy_step = 0
    rollout.prefix_runtime = PrefixRolloutRuntime(
        OmegaConf.create(
            {
                "runner": {},
                "algorithm": {},
                "env": {"train": {"env_type": "maniskill_rlt"}},
            }
        ),
        policy,
        _PrefixFeatureModel(),
        gate=gate,
    )

    def step(ranks, pixels, *, stage_id=0):
        shards = [
            {
                "obs": {
                    "main_images": torch.full((1, 2, 2, 3), pixel, dtype=torch.uint8),
                    "states": torch.zeros(1, 3),
                    "task_descriptions": ["insert"],
                }
            }
            for pixel in pixels
        ]
        for index, shard in enumerate(shards):
            shape = (1,) if index == 0 else (1, 4)
            shard["dones"] = torch.zeros(shape, dtype=torch.bool)
        payload = rollout._predict_eval_shards(
            shards, (), peer_ranks=ranks, stage_id=stage_id
        )
        assert isinstance(payload, ActionPayload)
        assert payload.actions.shape == (len(ranks), 4, 7)
        return payload.rollout_infos

    assert not step([7, 9], [10, 100])["rlt_gate_score_ready"].any()
    infos = step([9, 7], [105, 11])
    assert infos["rlt_gate_score_ready"].all()
    torch.testing.assert_close(
        infos["rlt_gate_score_min"][:, 0], torch.tensor([5.0, 1.0])
    )
    torch.testing.assert_close(
        step([7], [14])["rlt_gate_score_min"][:, 0], torch.tensor([3.0])
    )
    assert not step([7, 9], [14, 105], stage_id=1)["rlt_gate_score_ready"].any()

    from rlinf.data.schema.embodied_types import (
        PolicyInput,
        TrajectoryKey,
        TrajectorySource,
    )
    from rlinf.envs.layout import EnvLayout

    rollout.train_layout = EnvLayout(
        OmegaConf.create({"auto_reset": False}), 10, "env.train"
    )
    for epoch, chunk, pixel, ready in [
        (0, 0, 10, False),
        (0, 1, 12, True),
        (1, 0, 50, False),
    ]:
        request = PolicyInput(
            obs={
                "main_images": torch.full((1, 2, 2, 3), pixel, dtype=torch.uint8),
                "states": torch.zeros(1, 3),
                "task_descriptions": ["insert"],
            },
            sources=[TrajectorySource(TrajectoryKey(0, epoch, 7, 0, chunk), 1)],
        )
        _, result = rollout._predict_rollout_actions(request)
        assert bool(result["rollout_infos"]["rlt_gate_score_ready"].any()) is ready


def _prefix_pool_model(rlt_cfg):
    from rlinf.models.embodiment.openpi.tasks.eval import Pi0Eval

    model = Pi0Eval.__new__(Pi0Eval)
    torch.nn.Module.__init__(model)
    model.rlt_cfg = rlt_cfg
    return model


def test_encode_vlm_prefix_flat_mean_pool_with_mask():
    model = _prefix_pool_model(OpenPiPytorchRLTConfig(prefix_pool="masked_mean"))
    prefix = torch.tensor(
        [
            [[1.0, 0.0], [3.0, 0.0], [9.0, 0.0]],
            [[2.0, 0.0], [4.0, 0.0], [8.0, 0.0]],
        ]
    )
    mask = torch.tensor([[True, True, False], [True, False, False]])
    pooled = model._encode_vlm_prefix_flat(prefix, mask)
    torch.testing.assert_close(pooled[0], torch.tensor([2.0, 0.0]))
    torch.testing.assert_close(pooled[1], torch.tensor([2.0, 0.0]))


def test_encode_vlm_prefix_flat_mean_pool_without_mask():
    model = _prefix_pool_model(OpenPiPytorchRLTConfig(prefix_pool="mean"))
    prefix = torch.ones(2, 4, 3)
    pooled = model._encode_vlm_prefix_flat(prefix, torch.ones(2, 4, dtype=torch.bool))
    torch.testing.assert_close(pooled, torch.ones(2, 3))


def test_encode_vlm_prefix_flat_uses_shared_pool_prefix():
    from rlinf.models.embodiment.prefix_features import pool_prefix

    model = _prefix_pool_model(OpenPiPytorchRLTConfig(prefix_pool="last"))
    prefix = torch.arange(12, dtype=torch.float32).reshape(2, 2, 3)
    mask = torch.tensor([[True, False], [True, True]])
    pooled = model._encode_vlm_prefix_flat(prefix, mask)
    torch.testing.assert_close(pooled, pool_prefix(prefix, mask, mode="last"))


def test_prefix_pooling_requires_rlt_only_for_rlt_tokens():
    for pool, use_rlt, required in (
        ("masked_mean", False, False),
        ("rlt_token", True, True),
    ):
        model = _prefix_pool_model(
            OpenPiPytorchRLTConfig(use_rlt=use_rlt, prefix_pool=pool)
        )
        assert model._stage2_requires_rlt() is required


@pytest.mark.parametrize("image_only,expected", [(True, 2.0), (False, 51.0)])
def test_stage2_pooling_respects_explicit_image_only_setting(image_only, expected):
    from rlinf.models.embodiment.openpi.rlt_config import build_rlt_config

    cfg = OmegaConf.create(
        {
            "prefix": {"pool": "masked_mean", "image_only": image_only},
            "openpi": {"use_rlt": False},
        }
    )
    model = _prefix_pool_model(build_rlt_config(cfg.openpi, parent_cfg=cfg))
    hidden = torch.tensor([[[2.0], [4.0], [100.0]]])
    mask = torch.tensor([[True, False, True]])
    language = torch.ones(1, 1, dtype=torch.long)
    pooled = model._encode_stage2_z(hidden, mask, language)
    torch.testing.assert_close(pooled, torch.tensor([[expected]]))


@pytest.mark.parametrize(
    "config_name",
    [
        "maniskill_prefix_stage2_td3_mlp_steam",
    ],
)
def test_prefix_eval_config_validates_without_actor(monkeypatch, config_name):
    from rlinf.algorithms.prefix_off_policy.rollout import PrefixRolloutRuntime

    cfg = _compose_prefix_config(monkeypatch, "examples/embodiment/config", config_name)
    OmegaConf.resolve(cfg)
    cfg.runner.only_eval = True
    cfg.cluster.component_placement = {"env,rollout": "0"}
    del cfg.actor
    del cfg.algorithm.entropy_tuning
    del cfg.algorithm.target_policy_noise
    cfg.rollout.model.actor_head.noise_sigma = 0.27
    validate_embodied_cfg(cfg)
    model = get_model(cfg.rollout.model)
    assert isinstance(model, PrefixPolicy)
    runtime = PrefixRolloutRuntime(cfg, model, None)
    assert runtime.algorithm.target_policy_noise == pytest.approx(0.27)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"actor.model.forward_micro_batch_size": 0}, "positive int"),
        ({"actor.model.forward_micro_batch_size": 4}, "micro_batch_size"),
        ({"rollout.model.forward_micro_batch_size": 1}, "rollout.model"),
        (
            {"actor.micro_batch_size": 3, "actor.model.forward_micro_batch_size": 3},
            "envs per rollout worker",
        ),
        ({"env.train.total_num_envs": 5}, "positive multiple"),
        ({"actor.micro_batch_size": 0}, "positive int for actor.micro_batch_size"),
        ({"actor.micro_batch_size": True}, "positive int for actor.micro_batch_size"),
        ({"actor.global_batch_size": 3}, "divisible by the 2 actor workers"),
        ({"actor.micro_batch_size": 8}, "multiple of actor.micro_batch_size"),
    ],
)
def test_lingbotvlav2_rejects_invalid_batch_shapes(overrides, message):
    from rlinf.envs.layout import EnvLayout
    from rlinf.models.embodiment.lingbotvlav2.lingbotvlav2_config import (
        validate_batch_shape,
    )

    cfg = OmegaConf.create(
        {
            "actor": {
                "micro_batch_size": 2,
                "global_batch_size": 4,
                "model": {"forward_micro_batch_size": 2, "num_action_chunks": 50},
            },
            "rollout": {"model": {}},
            "env": {
                "train": {
                    "total_num_envs": 4,
                    "rollout_epoch": 1,
                    "max_steps_per_rollout_epoch": 100,
                }
            },
        }
    )
    for key, value in overrides.items():
        OmegaConf.update(cfg, key, value)
    with pytest.raises(ValueError, match=message):
        validate_batch_shape(
            cfg,
            EnvLayout(cfg.env.train, 2, "env.train"),
            rollout_world_size=2,
            actor_world_size=2,
            stage_num=1,
        )


@pytest.mark.parametrize(
    ("envs", "mbs", "gbs", "mix_envs", "world_sizes", "message"),
    [
        (((4, 100), (4, 100)), 2, 8, True, (2, 2, 2), None),
        (((2, 200), (2, 200)), 2, 8, True, (2, 2, 2), None),
        (
            ((4, 50), (4, 100)),
            2,
            4,
            True,
            (2, 2, 2),
            "split evenly into the 3 global batches",
        ),
        (((8, 200), (4, 200)), 6, 24, True, (3, 3, 2), "recompute micro batch"),
        (((4, 50), (4, 50)), 2, 8, False, (2, 2, 1), r"actor\.mix_envs=False"),
    ],
)
def test_lingbotvlav2_batch_shape_heterogeneous_envs(
    envs, mbs, gbs, mix_envs, world_sizes, message
):
    from rlinf.envs.layout import EnvLayout
    from rlinf.models.embodiment.lingbotvlav2.lingbotvlav2_config import (
        validate_batch_shape,
    )

    def env_cfg(total_num_envs, steps):
        return {
            "env_type": "robotwin",
            "total_num_envs": total_num_envs,
            "group_size": 1,
            "rollout_epoch": 1,
            "max_steps_per_rollout_epoch": steps,
            "max_episode_steps": steps,
            "auto_reset": False,
            "ignore_terminations": False,
        }

    (n_a, steps_a), (n_b, steps_b) = envs
    env_ws, rollout_ws, actor_ws = world_sizes
    cfg = OmegaConf.create(
        {
            "actor": {
                "micro_batch_size": mbs,
                "global_batch_size": gbs,
                "mix_envs": mix_envs,
                "model": {"forward_micro_batch_size": 2, "num_action_chunks": 50},
            },
            "rollout": {"model": {"forward_micro_batch_size": 2}},
            "env": {
                "train": {
                    "total_num_envs": n_a + n_b,
                    "envs": {
                        "alpha": env_cfg(n_a, steps_a),
                        "beta": env_cfg(n_b, steps_b),
                    },
                }
            },
        }
    )
    layout = EnvLayout(cfg.env.train, env_ws, "env.train")
    if message is None:
        validate_batch_shape(
            cfg,
            layout,
            rollout_world_size=rollout_ws,
            actor_world_size=actor_ws,
            stage_num=1,
        )
    else:
        with pytest.raises(ValueError, match=message):
            validate_batch_shape(
                cfg,
                layout,
                rollout_world_size=rollout_ws,
                actor_world_size=actor_ws,
                stage_num=1,
            )


def test_lingbotvlav2_names_the_placeholder_path_it_cannot_find(tmp_path):
    from rlinf.models.embodiment.lingbotvlav2.utils import validate_model_config

    required_paths = ("model_path", "tokenizer_path", "lingbotvlav2.stats_path")
    config = OmegaConf.create(
        {
            "model_path": str(tmp_path),
            "tokenizer_path": "/path/to/Qwen3-VL-4B-Instruct",
            "is_lora": False,
            "lingbotvlav2": {"stats_path": ""},
        }
    )
    with pytest.raises(FileNotFoundError, match="model.tokenizer_path"):
        validate_model_config(config, torch.bfloat16, required_paths)
    config.tokenizer_path = str(tmp_path)
    with pytest.raises(FileNotFoundError, match="model.lingbotvlav2.stats_path"):
        validate_model_config(config, torch.bfloat16, required_paths)


def test_lingbotvlav2_sft_muon_optimizer_groups(monkeypatch):
    from unittest.mock import MagicMock

    from hydra import compose, initialize_config_dir

    from rlinf.hybrid_engines.fsdp.muon import Muon
    from rlinf.hybrid_engines.fsdp.optim import CompositeOptimizer
    from rlinf.models.embodiment.lingbotvlav2.utils import build_moe_lr_multipliers
    from rlinf.workers.sft.fsdp_vla_sft_worker import FSDPVlaSftWorker

    root = Path(__file__).resolve().parents[2]
    monkeypatch.setenv("EMBODIED_PATH", str(root / "examples/sft"))
    with initialize_config_dir(
        config_dir=str(root / "examples/sft/config"), version_base="1.1"
    ):
        cfg = compose(config_name="robotwin_sft_lingbotvlav2")
    OmegaConf.resolve(cfg)

    train_cfg = {
        "use_moe": True,
        "use_moe_expert_lr": True,
        "token_moe_layers": [0],
        "token_num_experts": 32,
        "token_top_k": 4,
    }

    class Policy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lr_multipliers = build_moe_lr_multipliers(train_cfg)
            self.model = torch.nn.Module()
            self.model.layers = torch.nn.ModuleList([torch.nn.Module()])
            layer = self.model.layers[0]
            layer.mlp = torch.nn.Module()
            layer.mlp.experts = torch.nn.Module()
            layer.mlp.experts.gate_proj = torch.nn.Parameter(torch.randn(2, 3, 3))
            layer.input_layernorm = torch.nn.Module()
            layer.input_layernorm.beta = torch.nn.Linear(3, 3, bias=False)
            self.dense = torch.nn.Linear(3, 3)
            self.embed_tokens = torch.nn.Embedding(8, 3)
            self.pos_embed = torch.nn.Embedding(4, 3)
            self.hook_calls = 0

        def register_optimizer_hooks(self, optimizer):
            optimizer.register_step_pre_hook(
                lambda opt, args, kwargs: setattr(
                    self, "hook_calls", self.hook_calls + 1
                )
            )

    worker = object.__new__(FSDPVlaSftWorker)
    worker._cfg = cfg.actor
    worker._logger = MagicMock()
    worker.store_requires_grad_param_name = []

    model = Policy()
    optimizer = worker.build_optimizer(model)
    assert isinstance(optimizer, CompositeOptimizer)
    assert len(optimizer.optimizers) == 2
    muon_opt, adam_opt = optimizer.optimizers
    assert isinstance(muon_opt, Muon)
    assert isinstance(adam_opt, torch.optim.AdamW)

    muon_params = {p for g in muon_opt.param_groups for p in g["params"]}
    adam_params = {p for g in adam_opt.param_groups for p in g["params"]}
    assert muon_params == {
        model.model.layers[0].mlp.experts.gate_proj,
        model.model.layers[0].input_layernorm.beta.weight,
        model.dense.weight,
    }
    assert adam_params == {
        model.dense.bias,
        model.embed_tokens.weight,
        model.pos_embed.weight,
    }
    expected_lrs = [1e-4, 1e-4 * 8**0.5]
    assert sorted({g["lr"] for g in optimizer.param_groups}) == pytest.approx(
        expected_lrs
    )

    scheduler = worker.build_lr_scheduler(optimizer, cfg.actor.optim)
    assert model.hook_calls == 0
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    sum(p.square().sum() for p in model.parameters()).backward()
    optimizer.step()
    assert model.hook_calls == 1
    assert all(not torch.equal(before[n], p) for n, p in model.named_parameters())

    scheduler.step()
    assert optimizer.param_groups[0]["lr"] <= 1e-4
    assert optimizer.param_groups[0]["lr"] > 5e-5


def test_lingbotvlav2_register_optimizer_hooks_attaches_moe_hook(monkeypatch):
    pytest.importorskip("lingbotvla")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (8, 0))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device=None: "CPU test")
    from lingbotvla.models.vla.lingbot_vla.qwen2_action_expert import (
        Qwen2TokenMoeBlock,
    )

    from rlinf.models.embodiment.lingbotvlav2.lingbotvlav2_sft_model import (
        LingbotVLAV2SftModel,
    )

    def make_moe_block():
        block = Qwen2TokenMoeBlock.__new__(Qwen2TokenMoeBlock)
        torch.nn.Module.__init__(block)
        block.register_buffer("tokens_per_expert", torch.tensor([10.0, 2.0]))
        block.register_buffer("e_score_correction_bias", torch.zeros(2))
        block.register_buffer("last_tokens_per_expert", torch.zeros(2))
        return block

    param = torch.nn.Parameter(torch.randn(2, 2))
    adapter = LingbotVLAV2SftModel.__new__(LingbotVLAV2SftModel)
    torch.nn.Module.__init__(adapter)
    adapter.moe = make_moe_block()
    adapter._moe_load_balance_cfg = {
        "coeff": 0.5,
        "bias_centering": False,
        "update_interval": 1,
    }
    opt_sft = torch.optim.SGD([param], lr=1e-3)
    adapter.register_optimizer_hooks(opt_sft)
    opt_sft.step()
    torch.testing.assert_close(
        adapter.moe.e_score_correction_bias, torch.tensor([-0.5, 0.5])
    )
    torch.testing.assert_close(adapter.moe.tokens_per_expert, torch.zeros(2))

    adapter.moe = make_moe_block()
    adapter._moe_load_balance_cfg = None
    opt_no_moe = torch.optim.SGD([param], lr=1e-3)
    adapter.register_optimizer_hooks(opt_no_moe)
    opt_no_moe.step()
    torch.testing.assert_close(adapter.moe.e_score_correction_bias, torch.zeros(2))
    torch.testing.assert_close(adapter.moe.tokens_per_expert, torch.tensor([10.0, 2.0]))


def test_cosmos3_action_codec_validation_and_1d_array():
    from rlinf.models.embodiment.cosmos3.action_codec import Cosmos3ActionCodec

    with pytest.raises(ValueError, match="Invalid Cosmos3 size"):
        Cosmos3ActionCodec.parse_size("bogus")
    with pytest.raises(ValueError, match="positive"):
        Cosmos3ActionCodec.parse_size("0x192")

    codec = Cosmos3ActionCodec(
        {
            "size": "320x192",
            "raw_action_dim": 10,
            "num_action_chunks": 2,
            "action_normalization": "unknown_norm",
        }
    )
    codec.stats = {
        "q01": np.zeros(10, dtype=np.float32),
        "q99": np.ones(10, dtype=np.float32),
    }
    with pytest.raises(ValueError, match="Unsupported Cosmos3 action_normalization"):
        codec.denormalize(np.zeros((2, 10), dtype=np.float32))

    valid_codec = Cosmos3ActionCodec(
        {"size": "320x192", "raw_action_dim": 10, "num_action_chunks": 2}
    )
    one_d = np.array(
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0], dtype=np.float32
    )
    env_action = valid_codec.action_to_env(one_d)
    assert env_action.shape == (2, 7)
    with pytest.raises(ValueError, match="at least 10 action channels"):
        valid_codec.action_to_env(np.zeros((2, 7), dtype=np.float32))
    with pytest.raises(ValueError, match="non-finite"):
        valid_codec.action_to_env(np.full((2, 10), np.nan, dtype=np.float32))

    obs_mismatch = {
        "main_images": np.zeros((1, 8, 8, 3), dtype=np.uint8),
        "wrist_images": np.zeros((1, 4, 4, 3), dtype=np.uint8),
    }
    with pytest.raises(ValueError, match="matching shapes"):
        Cosmos3ActionCodec.prepare_images(obs_mismatch, 1, 16, 16)

    # Ordinary inference uses the first frame of each camera for each environment.
    frames = np.arange(4, dtype=np.uint8).reshape(2, 2, 1, 1, 1)
    main = np.tile(frames, (1, 1, 8, 8, 3))
    obs = {"main_images": main, "wrist_images": main + 10}
    images = Cosmos3ActionCodec.prepare_images(obs, 2, 16, 8)
    np.testing.assert_array_equal(
        images, np.concatenate([main[:, 0], main[:, 0] + 10], axis=2)
    )

    # Float [0, 1] frames from LeRobot round-trip back to exact uint8 pixel values.
    ramp = (
        torch.arange(256, dtype=torch.uint8).reshape(1, 1, 16, 16).expand(1, 3, 16, 16)
    )
    recovered = Cosmos3ActionCodec.camera_frames(ramp.float() / 255.0, image_size=16)
    assert torch.equal(recovered, ramp)


def test_cosmos3_action_model_load_state_dict_normalizes_wrapper_prefixes(monkeypatch):
    from types import SimpleNamespace

    from rlinf.models.embodiment.cosmos3.cosmos3_action_model import Cosmos3ActionModel
    from rlinf.scheduler import Worker

    class _WrappedLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self._checkpoint_wrapped_module = torch.nn.Linear(2, 2, bias=False)

    class _FakeOmni(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net = torch.nn.ModuleDict({"layer": _WrappedLayer()})

    model = Cosmos3ActionModel(_FakeOmni(), ema_enabled=False)
    expected = torch.full((2, 2), 5.0)
    incompatible = model.load_state_dict(
        {"omni.net.layer.weight": expected, "omni.net_ema.layer.weight": expected},
        strict=True,
    )
    assert not incompatible.missing_keys
    assert not incompatible.unexpected_keys
    torch.testing.assert_close(
        model.omni.net["layer"]._checkpoint_wrapped_module.weight, expected
    )
    monkeypatch.setattr(Worker, "torch_device_type", "xpu")
    monkeypatch.setattr(
        Worker,
        "torch_platform",
        SimpleNamespace(is_available=lambda: True, current_device=lambda: 3),
    )
    model.omni.tensor_kwargs = {"device": 0}
    assert model._compute_device() == torch.device("xpu", 0)
    model.omni.tensor_kwargs = {"device": "0"}
    assert model._compute_device() == torch.device("xpu", 0)
    model.omni.tensor_kwargs = {"device": "xpu"}
    assert model._compute_device() == torch.device("xpu", 3)
    model.omni.tensor_kwargs = {"device": torch.device("xpu")}
    assert model._compute_device() == torch.device("xpu", 3)
    model.omni.tensor_kwargs = {"device": torch.device("xpu", 1)}
    assert model._compute_device() == torch.device("xpu", 1)
    model.omni.tensor_kwargs = {"device": torch.device("cpu")}
    assert model._compute_device() == torch.device("cpu")


def test_cosmos3_guard_flash_attn_namespace_sets_version(monkeypatch):
    import importlib.metadata
    import sys
    import types

    from rlinf.models.embodiment.cosmos3 import _guard_flash_attn_namespace

    for preset, version_fn, expected in [
        (None, lambda _: "2.7.4", "2.7.4"),
        (
            None,
            lambda n: (_ for _ in ()).throw(importlib.metadata.PackageNotFoundError(n)),
            "0.0.0",
        ),
        ("2.8.0", lambda _: "2.7.4", "2.8.0"),
    ]:
        mod = types.ModuleType("flash_attn")
        if preset is not None:
            mod.__version__ = preset
        monkeypatch.setitem(sys.modules, "flash_attn", mod)
        monkeypatch.setattr(importlib.metadata, "version", version_fn)
        _guard_flash_attn_namespace()
        assert mod.__version__ == expected


def test_cosmos3_convert_checkpoint_export_from_template_handles_wrapped_keys(tmp_path):
    from safetensors.torch import load_file, save_file

    from toolkits.cosmos3.convert_checkpoint import export_from_template

    template = tmp_path / "template"
    for subdir in ("transformer", "text_tokenizer", "vae", "scheduler"):
        (template / subdir).mkdir(parents=True)
    (template / "model_index.json").write_text('{"_class_name": "Cosmos3"}')
    (template / "transformer" / "config.json").write_text("{}")
    save_file(
        {
            "layers.0.self_attn.add_q_proj.weight": torch.zeros(
                2, 2, dtype=torch.bfloat16
            ),
            "scale": torch.tensor(0.0, dtype=torch.float32),
        },
        template / "transformer" / "diffusion_pytorch_model.safetensors",
    )
    src = tmp_path / "full_weights.pt"
    torch.save(
        {
            "omni.net.language_model.model.layers.0._checkpoint_wrapped_module.self_attn.q_proj_moe_gen.weight": torch.full(
                (2, 2), 3.0, dtype=torch.float32
            ),
            "omni.net.scale": torch.tensor([2.5], dtype=torch.float32),
        },
        src,
    )
    out = tmp_path / "exported"
    exported = export_from_template(src, template, out, use_ema=False)
    tensors = load_file(
        exported / "transformer" / "diffusion_pytorch_model.safetensors"
    )
    assert tensors["layers.0.self_attn.add_q_proj.weight"].dtype == torch.bfloat16
    torch.testing.assert_close(
        tensors["layers.0.self_attn.add_q_proj.weight"],
        torch.full((2, 2), 3.0, dtype=torch.bfloat16),
    )
    assert tensors["scale"].shape == ()
    assert tensors["scale"].item() == 2.5


def test_cosmos3_sglang_adapter_preserves_seed_zero_and_independent_nft_seed():
    from rlinf.models.embodiment.cosmos3.sglang_adapter import Cosmos3SGLangAdapter
    from rlinf.models.embodiment.sglang_adapter import RequestContext

    cfg = OmegaConf.create(
        {
            "env": {"eval": {"env_type": "libero"}},
            "rollout": {
                "sglang": {"seed": 0, "server": {"batching_max_size": 4}},
                "model": {
                    "model_type": "cosmos3",
                    "size": "320x192",
                    "num_action_chunks": 16,
                    "num_frames": 17,
                    "raw_action_dim": 10,
                    "action_dim": 7,
                    "domain_name": "libero",
                },
            },
        }
    )
    adapter = Cosmos3SGLangAdapter(cfg, rank=0)
    obs = {
        "task_descriptions": ["pick up cup"],
        "main_images": np.zeros((1, 16, 16, 3), dtype=np.uint8),
    }
    payload, _ = adapter.encode_request(obs, mode="eval")
    assert payload["parameters"]["seed"] == 0

    ctx = adapter.prepare_request_context(obs, RequestContext(mode="train"))
    assert "seed" in ctx.extra and "nft_noise_seed" in ctx.extra
    train_payload, state = adapter.encode_request(
        obs,
        mode="train",
        context=RequestContext(mode="train", extra={"seed": 11, "nft_noise_seed": 22}),
    )
    assert train_payload["seed"] == 11
    assert state["nft_noise_seed"] == 22


@pytest.mark.parametrize(
    "case",
    ["missing_ema", "shape_mismatch", "bytes_metadata", "complete_ema", "skipped_ema"],
)
def test_cosmos3_native_checkpoint_validates_dcp_metadata(tmp_path, monkeypatch, case):
    import sys
    import types

    import torch.distributed.checkpoint as dcp

    from rlinf.models.embodiment.cosmos3.checkpoint_loader import (
        load_pretrained_checkpoint,
        native_checkpoint_covers_language_model,
    )
    from rlinf.models.embodiment.cosmos3.weight_mapping import strip_wrapper_prefixes

    def _make_net(fill: float) -> torch.nn.Module:
        inner = torch.nn.Module()
        inner.register_parameter("weight", torch.nn.Parameter(torch.full((2, 2), fill)))
        layer = torch.nn.Module()
        layer._checkpoint_wrapped_module = inner
        lm = torch.nn.Module()
        lm.layer = layer
        net = torch.nn.Module()
        net.language_model = lm
        net.action_head = torch.nn.Parameter(torch.full((2,), fill))
        return net

    model = torch.nn.Module()
    model.net = _make_net(1.0)
    model.net_ema = _make_net(-999.0)

    dcp_state = {
        "net.language_model.layer.weight": torch.full((2, 2), 2.0),
        "net.action_head": torch.full((2,), 3.0),
    }
    if case == "shape_mismatch":
        dcp_state["net_ema.language_model.layer.weight"] = torch.full((4, 4), 7.0)
        dcp_state["net_ema.action_head"] = torch.full((2,), 8.0)
    elif case == "bytes_metadata":
        dcp_state["net_ema.language_model.layer.weight"] = {"non_tensor": True}
        dcp_state["net_ema.action_head"] = torch.full((2,), 8.0)
    elif case in {"complete_ema", "skipped_ema"}:
        dcp_state["net_ema.language_model.layer.weight"] = torch.full((2, 2), 7.0)
        dcp_state["net_ema.action_head"] = torch.full((2,), 8.0)

    dcp_dir = tmp_path / "model"
    dcp.save(
        state_dict=dcp_state,
        storage_writer=dcp.FileSystemWriter(dcp_dir),
    )

    if case == "bytes_metadata":
        lm_bytes_dir = tmp_path / "lm_bytes"
        dcp.save(
            state_dict={"net.language_model.layer.weight": {"non_tensor": True}},
            storage_writer=dcp.FileSystemWriter(lm_bytes_dir),
        )
        assert not native_checkpoint_covers_language_model(model, str(lm_bytes_dir), [])
    elif case == "complete_ema":
        assert native_checkpoint_covers_language_model(model, str(tmp_path), [])
        assert not native_checkpoint_covers_language_model(
            model, str(tmp_path), ["language_model"]
        )

    def _fake_load_model(
        target, checkpoint_path, credential_path, keys_to_skip_loading
    ):
        skips = [k for k in (keys_to_skip_loading or []) if k]
        meta = dcp.FileSystemReader(checkpoint_path).read_metadata().state_dict_metadata
        targets = {
            strip_wrapper_prefixes(k): t
            for k, t in target.state_dict().items()
            if not any(s in strip_wrapper_prefixes(k) for s in skips)
            and getattr(meta.get(strip_wrapper_prefixes(k)), "size", None) == t.shape
        }
        if targets:
            dcp.load(
                state_dict=targets,
                storage_reader=dcp.FileSystemReader(checkpoint_path),
            )

    loader_mod = types.ModuleType("cosmos_framework.utils.generator.model_loader")
    loader_mod._is_safetensors_checkpoint = lambda path, cred: False
    loader_mod._load_model = _fake_load_model
    for name in (
        "cosmos_framework",
        "cosmos_framework.utils",
        "cosmos_framework.utils.generator",
    ):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(
        sys.modules, "cosmos_framework.utils.generator.model_loader", loader_mod
    )

    skips = ["net_ema"] if case == "skipped_ema" else []
    load_pretrained_checkpoint(model, str(tmp_path), "native", skips)
    expected = (7.0, 8.0) if case == "complete_ema" else (2.0, 3.0)
    torch.testing.assert_close(
        model.net_ema.language_model.layer._checkpoint_wrapped_module.weight,
        torch.full((2, 2), expected[0]),
    )
    torch.testing.assert_close(model.net_ema.action_head, torch.full((2,), expected[1]))


def test_openpi_tanh_gelu_and_bilinear_rotation(monkeypatch):
    import torch.nn.functional as F
    import torchvision.transforms.functional as TF

    from rlinf.models.embodiment.openpi.modules import model as openpi_model
    from rlinf.models.embodiment.openpi.modules import siglip
    from rlinf.models.embodiment.openpi.modules.utils import _gelu_glu_eager

    gate = torch.linspace(-3.0, 3.0, 17, dtype=torch.float32)
    val = torch.linspace(1.0, -1.0, 17, dtype=torch.float32)
    torch.testing.assert_close(
        _gelu_glu_eager(gate, val), F.gelu(gate, approximate="tanh") * val
    )

    mlp = siglip.MlpBlock(dim=4, mlp_dim=8)
    inp = torch.randn(2, 4)
    expected = mlp.fc2(F.gelu(mlp.fc1(inp), approximate="tanh"))
    torch.testing.assert_close(mlp(inp), expected)

    captured = {}
    orig_rotate = TF.rotate

    def spy_rotate(img, angle, *args, **kwargs):
        captured["interpolation"] = kwargs.get("interpolation")
        return orig_rotate(img, angle, *args, **kwargs)

    monkeypatch.setattr(TF, "rotate", spy_rotate)
    obs = openpi_model.Observation(
        images={"base_0_rgb": torch.zeros(1, 3, 16, 16)},
        image_masks={"base_0_rgb": torch.ones(1, dtype=torch.bool)},
        state=torch.zeros(1, 8),
    )
    openpi_model.preprocess_observation(
        obs, train=True, image_keys=("base_0_rgb",), image_resolution=(16, 16)
    )
    assert captured.get("interpolation") == TF.InterpolationMode.BILINEAR


def _tiny_pi0_rl(
    *,
    action_dim: int = 8,
    action_chunk: int = 4,
    action_env_dim: int = 7,
    num_steps: int = 3,
    **rl_overrides,
):
    from rlinf.models.embodiment.openpi.pi0_config import Pi0Config
    from rlinf.models.embodiment.openpi.tasks.rl import Pi0RL, Pi0RLConfig

    config = Pi0Config(
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        dtype="float32",
        action_dim=action_dim,
        action_horizon=4,
        max_token_len=6,
    )
    rl_defaults = {
        "noise_method": "flow_sde",
        "noise_level": 0.5,
        "joint_logprob": False,
        "is_nft": False,
        "train_expert_only": True,
    }
    rl_defaults.update(rl_overrides)
    with patch(
        "rlinf.models.embodiment.openpi.pi0.siglip.SigLIPViT",
        lambda **kw: SigLIPViT(
            variant="mu/32",
            pool_type="none",
            num_classes=kw["num_classes"],
            dtype_mm=kw["dtype_mm"],
        ),
    ):
        model = Pi0RL(
            config,
            num_steps=num_steps,
            action_chunk=action_chunk,
            action_env_dim=action_env_dim,
            rl_cfg=Pi0RLConfig(**rl_defaults),
        )
    model._input_transform_fn = lambda sample: sample
    model._output_transform_fn = lambda sample: sample
    return model, config


@pytest.mark.parametrize(
    "options",
    [
        {"ignore_last": True},
        {"joint_logprob": True},
        {"is_nft": True},
        {"rl_mode": "art", "noise_method": "flow_ode", "noise_level": 0.0},
    ],
)
@torch.no_grad()
def test_pi0_rl_denoising_keeps_timesteps_on_device(options):
    from torch.utils._python_dispatch import TorchDispatchMode

    from rlinf.models.embodiment.openpi.sampling import rl_sampler

    class NoScalarReads(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            assert func != torch.ops.aten._local_scalar_dense.default
            return func(*args, **(kwargs or {}))

    model, cfg = _tiny_pi0_rl(**options)
    model.eval()
    obs = cfg.fake_obs(batch_size=2)
    noise = torch.randn(2, cfg.action_horizon, cfg.action_dim)
    anchor = noise[:1] if "rl_mode" in options else None
    with (
        patch(
            "rlinf.models.embodiment.openpi.tasks.rl.random.randint", return_value=1
        ) as draw,
        patch.object(
            rl_sampler, "sample_mean_var", wraps=rl_sampler.sample_mean_var
        ) as sample,
        NoScalarReads(),
    ):
        _, result = model._predict_train(
            obs,
            noise=noise,
            rng=torch.Generator().manual_seed(42),
            compute_values=False,
            art_anchor_noise=anchor,
        )

    inds = result["forward_inputs"]["denoise_inds"]
    methods = [call.kwargs["noise_method"] for call in sample.call_args_list]
    if options.get("ignore_last"):
        draw.assert_called_once_with(0, 1)
        torch.testing.assert_close(inds, torch.ones_like(inds))
        assert methods == ["flow_ode", "flow_sde", "flow_ode"]
    else:
        draw.assert_not_called()
        torch.testing.assert_close(inds, torch.arange(3).expand(2, -1))
        expected = ["flow_ode"] * 9 if anchor is not None else ["flow_sde"] * 3
        assert methods == expected


def test_pi0_rl_kl_controls_replay_and_step_mismatch(monkeypatch):
    import rlinf.models.embodiment.openpi.kl as kl_mod
    from rlinf.models import build_model_kl_controller

    class _NoOpWork:
        def wait(self) -> None:
            return None

    monkeypatch.setattr(
        kl_mod.dist,
        "all_reduce",
        lambda tensor, group=None, async_op=False: _NoOpWork() if async_op else None,
    )

    model, cfg = _tiny_pi0_rl(
        action_dim=4,
        action_chunk=2,
        action_env_dim=3,
        collect_kl_stats=True,
        train_expert_only=True,
    )
    model.freeze_vlm()
    model.eval()

    obs = cfg.fake_obs(batch_size=2)
    noise = torch.randn(2, cfg.action_horizon, cfg.action_dim)
    rng = torch.Generator().manual_seed(0)
    with torch.no_grad():
        _, rollout_out = model._predict_train(
            obs, noise=noise, rng=rng, compute_values=False
        )
        _, eval_out = model._predict_eval(obs, noise=noise, rng=rng)

    rollout_mean = rollout_out["forward_inputs"][kl_mod.KL_CLIP_TRANSITION_MEAN]
    rollout_std = rollout_out["forward_inputs"][kl_mod.KL_CLIP_TRANSITION_STD]
    assert rollout_mean.shape == (2, 2, 3) and rollout_mean.dtype == torch.float32
    assert rollout_std.shape == (2, 2, 3) and rollout_std.dtype == torch.float32
    assert kl_mod.KL_CLIP_TRANSITION_MEAN not in eval_out["forward_inputs"]
    assert kl_mod.KL_CLIP_TRANSITION_STD not in eval_out["forward_inputs"]

    forward_inputs = dict(rollout_out["forward_inputs"])
    forward_inputs["obs_state"] = obs.state
    for cam in IMAGE_KEYS:
        forward_inputs[f"obs_image__{cam}"] = obs.images[cam]
        forward_inputs[f"obs_image_mask__{cam}"] = obs.image_masks[cam]

    run_cfg = OmegaConf.create(
        {
            "actor": {"model": {"model_type": "openpi"}},
            "algorithm": {
                "kl_clip_target": 0.05,
                "kl_stop": {"enabled": True, "target_kl": 0.05, "cache_prefix": True},
            },
        }
    )
    controller = build_model_kl_controller(
        run_cfg,
        model,
        score_fn=lambda inp, **kw: model.default_forward(
            inp, compute_values=False, **kw
        ),
        group=None,
    )
    assert controller is not None and controller.has_step_check

    controller.begin_round(2)
    clean_inputs, extra_kwargs, kl_state = controller.before_forward(forward_inputs)
    assert extra_kwargs == {
        "denoise_probe": "capture",
        "replay_cache": "prefix",
        "return_transition_stats": True,
    }
    assert kl_mod.KL_CLIP_TRANSITION_MEAN not in clean_inputs
    assert kl_mod.KL_CLIP_TRANSITION_MEAN in forward_inputs

    with torch.no_grad():
        out = model.default_forward(clean_inputs, compute_values=False, **extra_kwargs)
    assert out["transition_stats"]["mean"].shape == (2, 2, 3)
    assert out["transition_stats"]["mean"].dtype == torch.float32
    assert "denoise_probe" in out

    loss_kwargs = {
        "logprobs": out["logprobs"],
        "old_logprobs": rollout_out["prev_logprobs"],
        "advantages": torch.ones(2, 1),
        "loss_mask": torch.ones(2, 1, dtype=torch.bool),
        "clip_ratio_low": 0.2,
        "clip_ratio_high": 0.2,
    }
    controller.after_forward(out, loss_kwargs, kl_state)
    torch.testing.assert_close(loss_kwargs["clip_ratio_low"], torch.full((2,), 0.2))
    controller.finish_reference()

    with torch.no_grad():
        model.action_out_proj.weight.add_(0.5)
        with controller.check_step():
            pass
        shifted_out = model.default_forward(
            clean_inputs, return_transition_stats=True, compute_values=False
        )
    assert controller.stopped is True
    stop_metrics = controller.round_metrics(1, 4)
    assert stop_metrics["actor/kl_stop/stopped"] == 1
    assert stop_metrics["actor/kl_stop/last_kl"] >= 0.05
    shifted_kl = kl_mod.gaussian_transition_kl(
        rollout_mean,
        rollout_std,
        shifted_out["transition_stats"]["mean"],
        shifted_out["transition_stats"]["std"],
    )
    assert torch.isfinite(shifted_kl).all() and (shifted_kl > 0).all()

    controller.end_round()
    clip_metrics = controller.reduce_round_metrics(lambda d, op: d)
    assert clip_metrics["actor/conditional_kl_mean"] == pytest.approx(0.0, abs=1e-5)

    bad_inputs = {**clean_inputs, "chains": clean_inputs["chains"][:, :-1]}
    with pytest.raises(
        ValueError, match="Expected 3 denoise steps in actor replay, got 2"
    ):
        model.default_forward(
            bad_inputs, return_transition_stats=True, compute_values=False
        )


def test_pi0_rl_kl_controls_reject_unsupported_models_and_configs():
    from rlinf.models import build_model_kl_controller
    from rlinf.models.embodiment.openpi.kl import validate_openpi_rl_transition_cfg
    from rlinf.models.embodiment.openpi.tasks.rl import Pi0RLConfig

    base_kwargs = {
        "noise_method": "flow_sde",
        "noise_level": 0.5,
        "joint_logprob": False,
        "is_nft": False,
    }
    for overrides, num_steps, pattern in (
        ({"noise_method": "flow_ode"}, 3, "noise_method='flow_sde'"),
        ({"joint_logprob": True}, 3, "joint_logprob=False"),
        ({"is_nft": True}, 3, "is_nft=False"),
        ({"noise_level": 0.0}, 3, "finite positive noise_level"),
        ({"noise_level": float("inf")}, 3, "finite positive noise_level"),
        ({}, 0, "num_steps >= 1"),
    ):
        with pytest.raises(ValueError, match=pattern):
            validate_openpi_rl_transition_cfg(
                Pi0RLConfig(**{**base_kwargs, **overrides}), num_steps
            )

    with pytest.raises(ValueError, match="joint_logprob=False"):
        _tiny_pi0_rl(collect_kl_stats=True, joint_logprob=True)

    model, _ = _tiny_pi0_rl(joint_logprob=True)
    with pytest.raises(ValueError, match="joint_logprob=False"):
        model.default_forward({}, return_transition_stats=True, compute_values=False)
    with pytest.raises(ValueError, match="joint_logprob=True"):
        model.default_forward({}, denoise_probe="capture", replay_cache="observation")

    class _DummyPolicy(BasePolicy):
        def default_forward(self, **kwargs):
            return {}

        def predict_action_batch(self, **kwargs):
            return None

    disabled_cfg = OmegaConf.create(
        {"actor": {"model": {"model_type": "openpi"}}, "algorithm": {}}
    )
    assert (
        build_model_kl_controller(
            disabled_cfg, model, score_fn=lambda *a, **kw: {}, group=None
        )
        is None
    )
    openpi_cfg = OmegaConf.create(
        {
            "actor": {"model": {"model_type": "openpi"}},
            "algorithm": {"kl_clip_target": 0.05},
        }
    )
    with pytest.raises(NotImplementedError, match="require Pi0RL"):
        build_model_kl_controller(
            openpi_cfg, object(), score_fn=lambda *a, **kw: {}, group=None
        )
    openvla_cfg = OmegaConf.create(
        {
            "actor": {"model": {"model_type": "openvla"}},
            "algorithm": {"kl_clip_target": 0.05},
        }
    )
    with pytest.raises(NotImplementedError, match="currently only support openpi"):
        build_model_kl_controller(
            openvla_cfg, _DummyPolicy(), score_fn=lambda *a, **kw: {}, group=None
        )


def test_openpi_kl_controls_hydra_config_integration(monkeypatch):
    from hydra import compose, initialize_config_dir

    config_dir = Path(__file__).resolve().parents[2] / "examples/embodiment/config"
    monkeypatch.setenv("EMBODIED_PATH", str(config_dir.parent))
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        base_cfg = compose(config_name="libero_object_ppo_openpi")

    def _with_overrides(overrides: dict[str, object]):
        cfg = copy.deepcopy(base_cfg)
        for path, value in overrides.items():
            OmegaConf.update(cfg, path, value, merge=False, force_add=True)
        if cfg.runner.only_eval:
            cfg.rollout.model = copy.deepcopy(cfg.actor.model)
            cfg.rollout.model.openpi.task = "eval"
        return cfg

    # Combined kl_stop + kl_clip_target derives _collect_kl_stats on a struct Hydra config.
    both_cfg = _with_overrides(
        {
            "algorithm.kl_clip_target": 0.05,
            "algorithm.kl_stop": {
                "enabled": True,
                "target_kl": 0.05,
                "cache_prefix": True,
            },
        }
    )
    validate_embodied_cfg(both_cfg)
    assert both_cfg.actor.model.openpi._collect_kl_stats is True

    # kl_stop alone does not enable rollout transition stats collection.
    stop_only_cfg = _with_overrides(
        {"algorithm.kl_stop": {"enabled": True, "target_kl": 0.05}}
    )
    validate_embodied_cfg(stop_only_cfg)
    assert (
        OmegaConf.select(
            stop_only_cfg, "actor.model.openpi._collect_kl_stats", default=False
        )
        is False
    )

    # only_eval skips training KL control checks even with non-training overrides.
    eval_cfg = _with_overrides(
        {
            "runner.only_eval": True,
            "algorithm.kl_stop": True,
            "algorithm.kl_clip_target": 0.0,
        }
    )
    validate_embodied_cfg(eval_cfg)

    for overrides, pattern in (
        (
            {
                "algorithm.kl_stop": {
                    "enabled": True,
                    "target_kl": 0.05,
                    "cache_prefix": True,
                },
                "actor.model.openpi.train_expert_only": False,
            },
            "algorithm.kl_stop.cache_prefix requires",
        ),
        (
            {
                "algorithm.kl_stop": {"enabled": True, "target_kl": 0.05},
                "actor.model.model_type": "openvla_oft",
            },
            "algorithm.kl_stop currently only supports openpi",
        ),
    ):
        with pytest.raises(ValueError, match=pattern):
            validate_embodied_cfg(_with_overrides(overrides))


def test_openpi_select_replay_cache_modes_and_rejections():
    model, _ = _tiny_pi0_rl(train_expert_only=False)
    assert model.select_replay_cache(False) == "observation"
    with pytest.raises(ValueError, match="frozen parameters"):
        model.select_replay_cache(True)

    model.freeze_vlm()
    assert model.select_replay_cache(False) == "vision"
    assert model.select_replay_cache(True) == "prefix"

    model.img.encoder.layers[0].dropout1.p = 0.1
    assert model.select_replay_cache(False) == "observation"
    with pytest.raises(ValueError, match="dropout-free"):
        model.select_replay_cache(True)

    model.img.encoder.layers[0].dropout1.p = 0.0
    next(model.llm.layers[0].mlps[0].parameters()).requires_grad_(True)
    assert model.select_replay_cache(False) == "vision"
    with pytest.raises(ValueError, match="frozen parameters"):
        model.select_replay_cache(True)


@pytest.mark.parametrize("replay_cache", ["observation", "vision", "prefix"])
def test_openpi_replay_cache_capture_score_parity(replay_cache):
    torch.manual_seed(0)
    model, _ = _tiny_pi0_rl(train_expert_only=replay_cache != "observation")
    if replay_cache != "observation":
        model.freeze_vlm()
    model.train()

    batch_size = 2
    forward_inputs = {
        **{
            f"obs_image__{name}": torch.randn(batch_size, 224, 224, 3)
            for name in IMAGE_KEYS
        },
        **{
            f"obs_image_mask__{name}": torch.ones(batch_size, dtype=torch.bool)
            for name in IMAGE_KEYS
        },
        "obs_state": torch.randn(batch_size, 8),
        "tokenized_prompt": torch.randint(0, 32, (batch_size, 6)),
        "tokenized_prompt_mask": torch.ones(batch_size, 6, dtype=torch.bool),
        "chains": torch.randn(batch_size, 4, 4, 8),
        "denoise_inds": torch.tensor([[0], [1]], dtype=torch.long),
    }

    captured = model.default_forward(
        forward_inputs, denoise_probe="capture", replay_cache=replay_cache
    )
    probe = captured["denoise_probe"]
    scored = model.default_forward(
        probe["probe_inputs"], denoise_probe="score", replay_cache=replay_cache
    )

    torch.testing.assert_close(scored["mean"], probe["mean"])
    torch.testing.assert_close(scored["std"], probe["std"])

    with torch.no_grad():
        model.action_out_proj.weight.add_(0.25)
    rescored = model.default_forward(
        probe["probe_inputs"], denoise_probe="score", replay_cache=replay_cache
    )
    assert not torch.allclose(rescored["mean"], probe["mean"])


@pytest.mark.parametrize("main_key", ["base_0_rgb", "left_wrist_0_rgb"])
@pytest.mark.parametrize("stacked", [False, True])
def test_arx5_sft_and_eval_preserve_camera_identity(main_key, stacked):
    from rlinf.models.embodiment.openpi.policies.dual_arm_tcp_rot6d_policy import (
        DualArmTcpRot6dInputs,
    )

    names = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
    images = {
        key: np.full((8, 8, 3), i + 1, dtype=np.uint8) for i, key in enumerate(names)
    }
    extra = [images[key] for key in names if key != main_key]
    raw = {
        "observation/image": images[main_key],
        "observation/state": np.arange(20),
        "prompt": b"pick up",
    }
    if stacked:
        raw["observation/extra_view_image"] = np.stack(extra)
    else:
        for i, image in enumerate(extra):
            raw[f"observation/extra_view_image-{i}"] = (
                image.transpose(2, 0, 1).astype(np.float32) / 255
            )
    result = DualArmTcpRot6dInputs(main_image_key=main_key, pad_in_input=False)(raw)
    for key in names:
        np.testing.assert_array_equal(result["image"][key], images[key])
    np.testing.assert_array_equal(result["state"], np.r_[2:11, 0:1, 11:20, 1:2])
    assert result["prompt"] == "pick up"
    assert all(result["image_mask"].values())

    if main_key == "left_wrist_0_rgb" and not stacked:
        padded = DualArmTcpRot6dInputs(action_dim=32)(
            {**raw, "actions": np.zeros((2, 20), dtype=np.float32)}
        )
        assert padded["state"].shape == (32,)
        assert padded["actions"].shape == (2, 32)
        for key in names:
            np.testing.assert_array_equal(padded["image"][key], images[key])


def test_arx5_sft_delta_normalization_round_trips_to_eval_actions():
    from scipy.spatial.transform import Rotation

    from rlinf.models.embodiment.openpi.policies.dual_arm_tcp_rot6d_policy import (
        DualArmTcpRot6dInputs,
        DualArmTcpRot6dOutputs,
    )
    from rlinf.models.embodiment.openpi.transforms import core as transforms
    from rlinf.models.embodiment.openpi.transforms.normalize import NormStats
    from rlinf.models.embodiment.openpi.transforms.rigid_body_delta import (
        DUAL_ARM_ROT6D_LAYOUT,
        RigidBodyAbsoluteActions,
        RigidBodyDeltaActions,
    )
    from rlinf.utils.rot6d import matrix_to_rot6d

    state = np.zeros(20, dtype=np.float32)
    state[:2] = [-0.3, 0.7]
    state[2:5], state[11:14] = [0.2, 0.1, 0.3], [-0.2, 0.4, 0.1]
    state[5:11] = matrix_to_rot6d(Rotation.from_euler("z", 0.7).as_matrix())
    state[14:20] = matrix_to_rot6d(Rotation.from_euler("x", -0.4).as_matrix())
    frame = {
        "observation/state": state,
        "observation/image": np.zeros((8, 8, 3), dtype=np.uint8),
        "observation/extra_view_image": np.zeros((2, 8, 8, 3), dtype=np.uint8),
    }
    mapped = DualArmTcpRot6dInputs(main_image_key="base_0_rgb", pad_in_input=False)(
        frame
    )
    absolute = np.tile(mapped["state"], (4, 1))
    absolute[:, :3] += [0.05, -0.02, 0.03]
    absolute[:, 13:19] = matrix_to_rot6d(Rotation.from_euler("y", 0.3).as_matrix())
    absolute[:, [9, 19]] = [0.8, -0.5]
    stats = {
        key: NormStats(
            mean=np.zeros(20),
            std=np.ones(20),
            q01=np.full(20, -2.0),
            q99=np.full(20, 2.0),
        )
        for key in ["state", "actions"]
    }
    inputs = transforms.compose(
        [
            RigidBodyDeltaActions(DUAL_ARM_ROT6D_LAYOUT),
            transforms.Normalize(stats, use_quantiles=True),
            transforms.PadStatesAndActions(32),
        ]
    )
    encoded = inputs({"state": mapped["state"].copy(), "actions": absolute.copy()})
    assert encoded["state"].shape == (32,)
    assert encoded["actions"].shape == (4, 32)
    outputs = transforms.compose(
        [
            transforms.Unnormalize(stats, use_quantiles=True),
            RigidBodyAbsoluteActions(DUAL_ARM_ROT6D_LAYOUT),
            DualArmTcpRot6dOutputs(),
        ]
    )
    recovered = outputs(encoded)["actions"]
    np.testing.assert_allclose(recovered, absolute, atol=1e-5)


def test_arx5_sft_eval_configs_agree(monkeypatch):
    from hydra import compose, initialize_config_dir

    root = Path(__file__).resolve().parents[2]
    monkeypatch.setenv("EMBODIED_PATH", str(root / "examples/sft"))
    with initialize_config_dir(
        version_base=None, config_dir=str(root / "examples/sft/config")
    ):
        sft = compose(config_name="realworld_sft_openpi_dual_arx5_tcp_rot6d")
    monkeypatch.setenv("EMBODIED_PATH", str(root / "examples/embodiment"))
    for key in ("ARX5_SFT_CHECKPOINT", "ARX5_NORM_STATS", "ARX5_TASK_DESCRIPTION"):
        monkeypatch.setenv(key, "test-placeholder")
    with initialize_config_dir(
        version_base=None, config_dir=str(root / "evaluations/realworld")
    ):
        evaluation = compose(config_name="realworld_dual_arx5_openpi_pi05_eval")
    from rlinf.config import validate_only_eval_rollout_model
    from rlinf.robotics import DualARX5Config

    validate_only_eval_rollout_model(evaluation.rollout.model)
    train_model, eval_model = sft.actor.model, evaluation.rollout.model
    assert train_model.action_dim == eval_model.action_dim == 20
    assert train_model.openpi.action_horizon == eval_model.openpi.action_horizon == 20
    assert train_model.openpi.config_name == eval_model.openpi.config_name
    assert (
        train_model.openpi.discrete_state_input
        is eval_model.openpi.discrete_state_input
        is False
    )
    assert (
        train_model.openpi_data.main_image_key
        == eval_model.openpi_data.main_image_key
        == evaluation.env.eval.main_image_key
    )
    hardware = evaluation.cluster.node_groups[0].hardware.configs[0]
    DualARX5Config(**OmegaConf.to_container(hardware, resolve=True))
    assert evaluation.env.eval.total_num_envs == 1
    assert evaluation.cluster.component_placement.rollout == 0


def _build_tiny_openpi_cfg_model(
    monkeypatch,
    *,
    num_steps: int = 2,
    action_chunk: int = 4,
    action_env_dim: int = 7,
    config_name: str = "pi05_libero",
    state_indices: list[int] | None = None,
    pi0_overrides: dict | None = None,
    cfg_overrides: dict | None = None,
):
    from rlinf.models.embodiment.openpi.modules import gemma, siglip, utils
    from rlinf.models.embodiment.openpi.pi0_config import Pi0Config
    from rlinf.models.embodiment.openpi.tasks.cfg import Pi0CFG, Pi0CFGConfig

    monkeypatch.setattr(gemma, "PALIGEMMA_VOCAB_SIZE", 32)
    monkeypatch.setattr(utils, "_torch_compile_enabled", False)
    monkeypatch.setattr(
        siglip,
        "_decode_variant",
        lambda variant: {
            "width": 32,
            "depth": 1,
            "num_heads": 4,
            "mlp_dim": 64,
            "patch_size": (14, 14),
        },
    )
    pi0_defaults = {
        "dtype": "float32",
        "pi05": True,
        "paligemma_variant": "dummy",
        "action_expert_variant": "dummy",
        "action_dim": 8,
        "action_horizon": 4,
        "max_token_len": 6,
    }
    if pi0_overrides:
        pi0_defaults.update(pi0_overrides)
    cfg_defaults = {
        "cfgrl_guidance_scale": 1.5,
        "unconditional_prob": 0.3,
        "guidance_type": "positive",
        "positive_only_conditional": False,
        "train_expert_only": False,
    }
    if cfg_overrides:
        cfg_defaults.update(cfg_overrides)

    return Pi0CFG(
        Pi0Config(**pi0_defaults),
        num_steps=num_steps,
        action_chunk=action_chunk,
        action_env_dim=action_env_dim,
        config_name=config_name,
        state_indices=state_indices,
        cfg_cfg=Pi0CFGConfig(**cfg_defaults),
    )


def _make_tiny_cfg_observation(batch_size: int = 2, token_len: int = 6):
    from rlinf.models.embodiment.openpi.tasks.cfg import CFGObservation

    img = torch.zeros(batch_size, 14, 14, 3, dtype=torch.float32)
    mask = torch.ones(batch_size, dtype=torch.bool)
    return CFGObservation(
        images={
            "base_0_rgb": img.clone(),
            "left_wrist_0_rgb": img.clone(),
            "right_wrist_0_rgb": img.clone(),
        },
        image_masks={
            "base_0_rgb": mask.clone(),
            "left_wrist_0_rgb": mask.clone(),
            "right_wrist_0_rgb": mask.clone(),
        },
        state=torch.zeros(batch_size, 8, dtype=torch.float32),
        tokenized_prompt=torch.full((batch_size, token_len), 1, dtype=torch.long),
        tokenized_prompt_mask=torch.ones(batch_size, token_len, dtype=torch.bool),
        tokenized_positive_guidance_prompt=torch.full(
            (batch_size, token_len), 2, dtype=torch.long
        ),
        tokenized_positive_guidance_prompt_mask=torch.ones(
            batch_size, token_len, dtype=torch.bool
        ),
        tokenized_negative_guidance_prompt=torch.full(
            (batch_size, token_len), 3, dtype=torch.long
        ),
        tokenized_negative_guidance_prompt_mask=torch.ones(
            batch_size, token_len, dtype=torch.bool
        ),
    )


def test_openpi_cfg_config_and_observation_validation(monkeypatch):
    from torch.utils._pytree import tree_map

    from rlinf.models.embodiment.openpi.tasks.cfg import (
        CFGObservation,
        Pi0CFGConfig,
    )
    from rlinf.utils.pytree import register_pytree_dataclasses

    with pytest.raises(ValueError, match="guidance_type"):
        Pi0CFGConfig(guidance_type="invalid")
    with pytest.raises(ValueError, match="unconditional_prob"):
        Pi0CFGConfig(unconditional_prob=1.5)
    with pytest.raises(ValueError, match="incompatible"):
        Pi0CFGConfig(positive_only_conditional=True, guidance_type="negative")
    with pytest.raises(ValueError, match="num_steps"):
        _build_tiny_openpi_cfg_model(monkeypatch, num_steps=0)
    with pytest.raises(ValueError, match="num_steps"):
        _build_tiny_openpi_cfg_model(monkeypatch, num_steps=True)

    raw_uint8 = torch.full((2, 4, 4, 3), 255, dtype=torch.uint8)
    raw_np_uint8 = np.zeros((2, 4, 4, 3), dtype=np.uint8)
    raw_dict = {
        "image": {"base_0_rgb": raw_uint8, "left_wrist_0_rgb": raw_np_uint8},
        "image_mask": {
            "base_0_rgb": torch.ones(2, dtype=torch.bool),
            "left_wrist_0_rgb": torch.ones(2, dtype=torch.bool),
        },
        "state": torch.zeros(2, 8),
        "tokenized_prompt": torch.ones(2, 4, dtype=torch.long),
        "tokenized_prompt_mask": torch.ones(2, 4, dtype=torch.bool),
        "tokenized_positive_guidance_prompt": torch.full((2, 4), 2, dtype=torch.long),
        "tokenized_positive_guidance_prompt_mask": torch.ones(2, 4, dtype=torch.bool),
    }
    obs = CFGObservation.from_dict(raw_dict)
    # Non-mutating image conversion
    assert raw_dict["image"]["base_0_rgb"].dtype == torch.uint8
    assert obs.images["base_0_rgb"].dtype == torch.float32
    assert torch.allclose(
        obs.images["base_0_rgb"], torch.ones_like(obs.images["base_0_rgb"])
    )
    assert torch.allclose(
        obs.images["left_wrist_0_rgb"], -torch.ones_like(obs.images["left_wrist_0_rgb"])
    )

    # PyTree round-trip preserves CFG fields
    register_pytree_dataclasses(obs)
    cloned = tree_map(lambda x: x.clone() if isinstance(x, torch.Tensor) else x, obs)
    assert isinstance(cloned, CFGObservation)
    assert torch.equal(
        cloned.tokenized_positive_guidance_prompt,
        obs.tokenized_positive_guidance_prompt,
    )
    assert cloned.tokenized_negative_guidance_prompt is None

    # Paired prompt/mask checks
    bad_pos = dict(raw_dict)
    bad_pos.pop("tokenized_positive_guidance_prompt_mask")
    with pytest.raises(ValueError, match="tokenized_positive_guidance_prompt"):
        CFGObservation.from_dict(bad_pos)

    bad_neg = {**raw_dict, "tokenized_negative_guidance_prompt": torch.zeros(2, 4)}
    with pytest.raises(ValueError, match="tokenized_negative_guidance_prompt"):
        CFGObservation.from_dict(bad_neg)


def test_openpi_cfg_routing_masks():
    from rlinf.models.embodiment.openpi.tasks.cfg import compute_cfg_routing_masks

    adv = torch.tensor([True, True, False, False])
    rv = torch.tensor([0.8, 0.1, 0.8, 0.1])

    pos_only = compute_cfg_routing_masks(
        adv, positive_only_conditional=True, unconditional_prob=0.5, random_values=rv
    )
    assert pos_only["positive_conditional_mask"].tolist() == [True, False, False, False]
    assert pos_only["positive_unconditional_mask"].tolist() == [
        False,
        True,
        False,
        False,
    ]
    assert pos_only["negative_conditional_mask"].tolist() == [
        False,
        False,
        False,
        False,
    ]
    assert pos_only["negative_unconditional_mask"].tolist() == [
        False,
        False,
        True,
        True,
    ]
    assert pos_only["conditional_mask"].tolist() == [True, False, False, False]

    both = compute_cfg_routing_masks(
        adv, positive_only_conditional=False, unconditional_prob=0.5, random_values=rv
    )
    assert both["positive_conditional_mask"].tolist() == [True, False, False, False]
    assert both["negative_conditional_mask"].tolist() == [False, False, True, False]
    assert both["conditional_mask"].tolist() == [True, False, True, False]


def test_openpi_cfg_transforms_and_env_io(monkeypatch):
    from rlinf.data.datasets.recap.cfg_model import (
        CFGObservation as RecapCFGObservation,
    )
    from rlinf.data.datasets.recap.cfg_model import (
        TokenizePromptWithGuidance as RecapTokenizePromptWithGuidance,
    )
    from rlinf.models.embodiment.openpi.tasks.cfg import (
        CFGObservation,
        TokenizePromptWithGuidance,
        replace_prompt_tokenizer_with_guidance,
    )

    assert RecapCFGObservation is CFGObservation
    assert RecapTokenizePromptWithGuidance is TokenizePromptWithGuidance

    seen_calls: list[tuple[str, int | None]] = []

    class _FakeTokenizer:
        def tokenize(self, prompt: str, state=None):
            state_len = None if state is None else int(np.asarray(state).shape[-1])
            seen_calls.append((prompt, state_len))
            val = (
                2
                if "Advantage: positive" in prompt
                else 3
                if "Advantage: negative" in prompt
                else 1
            )
            return np.full(6, val, dtype=np.int64), np.ones(6, dtype=bool)

    class TokenizePrompt:
        def __init__(self, tokenizer, discrete_state_input=True):
            self.tokenizer = tokenizer
            self.discrete_state_input = discrete_state_input

        def __call__(self, data):
            raise AssertionError("TokenizePrompt should have been replaced")

    def _pack(sample):
        img = np.asarray(sample["observation/image"])
        return {
            "image": {
                "base_0_rgb": img,
                "left_wrist_0_rgb": img,
                "right_wrist_0_rgb": img,
            },
            "image_mask": {
                "base_0_rgb": np.bool_(True),
                "left_wrist_0_rgb": np.bool_(True),
                "right_wrist_0_rgb": np.bool_(True),
            },
            "state": np.asarray(sample["observation/state"], dtype=np.float32),
            "prompt": sample["prompt"],
        }

    def _pad_state(sample):
        pad = 8 - sample["state"].shape[-1]
        sample = dict(sample)
        sample["state"] = np.pad(sample["state"], (0, pad))
        return sample

    def _slice_out(sample):
        return {"actions": np.asarray(sample["actions"])[..., :7]}

    model = _build_tiny_openpi_cfg_model(monkeypatch)
    with pytest.raises(ValueError, match="TokenizePrompt"):
        replace_prompt_tokenizer_with_guidance([_pack])

    model.setup_transforms(
        [
            _pack,
            TokenizePrompt(_FakeTokenizer(), discrete_state_input=True),
            _pad_state,
        ],
        [_slice_out],
    )
    model.register_env_io(
        "alt_env",
        config_name="pi05_libero",
        action_env_dim=7,
        transforms=[
            _pack,
            TokenizePrompt(_FakeTokenizer(), discrete_state_input=True),
            _pad_state,
        ],
        output_transforms=[_slice_out],
    )

    env_obs = {
        "main_images": torch.zeros(2, 14, 14, 3, dtype=torch.uint8),
        "wrist_images": None,
        "states": torch.ones(2, 5, dtype=torch.float32),
        "task_descriptions": ["pick cup", "place cup"],
    }
    obs = model.env_obs_to_observation(env_obs)
    assert isinstance(obs, CFGObservation)
    assert obs.state.shape == (2, 8)
    assert obs.tokenized_positive_guidance_prompt.eq(2).all()
    assert obs.tokenized_negative_guidance_prompt.eq(3).all()
    # Every prompt (base, positive, negative) saw unpadded state_len=5 before _pad_state
    assert len(seen_calls) == 6
    assert all(state_len == 5 for _, state_len in seen_calls)

    # Per-env registered I/O also wraps TokenizePrompt with TokenizePromptWithGuidance
    alt_obs = model.env_obs_to_observation(env_obs, env_name="alt_env")
    assert isinstance(alt_obs, CFGObservation)
    assert alt_obs.tokenized_positive_guidance_prompt.eq(2).all()
    assert alt_obs.tokenized_negative_guidance_prompt.eq(3).all()


def test_openpi_cfg_forward_and_metrics(monkeypatch):
    from rlinf.models.embodiment.base_policy import ForwardType
    from rlinf.models.embodiment.openpi.modules.model import Observation

    model = _build_tiny_openpi_cfg_model(
        monkeypatch,
        cfg_overrides={
            "positive_only_conditional": False,
            "unconditional_prob": 0.5,
            "train_expert_only": True,
        },
    )
    model.freeze_vlm()
    model.train()
    assert not model.img.training

    obs = _make_tiny_cfg_observation(batch_size=4, token_len=6)
    actions = torch.randn(4, 4, 8)
    advantage = torch.tensor([True, True, False, False])
    random_values = torch.tensor([0.9, 0.1, 0.9, 0.1])

    captured_prompts = []
    orig_compute_loss = model.compute_loss

    def _spy_compute_loss(routed_obs, act, **kwargs):
        assert type(routed_obs) is Observation
        captured_prompts.append(routed_obs.tokenized_prompt.clone())
        return orig_compute_loss(routed_obs, act, **kwargs)

    monkeypatch.setattr(model, "compute_loss", _spy_compute_loss)
    loss, metrics = model(
        forward_type=ForwardType.CFG,
        data={"observation": obs, "actions": actions, "advantage": advantage},
        random_values=random_values,
        time=torch.full((4,), 0.5),
        noise=torch.zeros_like(actions),
    )
    assert loss.ndim == 0 and torch.isfinite(loss)
    # Sample 0: pos cond (2); sample 1: pos uncond (1); sample 2: neg cond (3); sample 3: neg uncond (1)
    assert captured_prompts[-1][:, 0].tolist() == [2, 1, 3, 1]
    expected_metric_keys = {
        "conditional_count",
        "unconditional_count",
        "conditional_loss_sum",
        "unconditional_loss_sum",
        "positive_label_count",
        "negative_label_count",
        "positive_conditional_count",
        "positive_unconditional_count",
        "negative_conditional_count",
        "negative_unconditional_count",
        "positive_conditional_loss_sum",
        "positive_unconditional_loss_sum",
        "negative_conditional_loss_sum",
        "negative_unconditional_loss_sum",
    }
    assert set(metrics.keys()) == expected_metric_keys
    assert metrics["conditional_count"] == 2
    assert metrics["unconditional_count"] == 2
    assert metrics["positive_label_count"] == 2
    assert metrics["negative_label_count"] == 2
    assert metrics["positive_conditional_count"] == 1
    assert metrics["positive_unconditional_count"] == 1
    assert metrics["negative_conditional_count"] == 1
    assert metrics["negative_unconditional_count"] == 1
    assert metrics["conditional_loss_sum"] == pytest.approx(
        metrics["positive_conditional_loss_sum"]
        + metrics["negative_conditional_loss_sum"],
        rel=1e-5,
    )
    assert metrics["conditional_loss_sum"] + metrics[
        "unconditional_loss_sum"
    ] == pytest.approx(4.0 * loss.item(), rel=1e-5)
    loss.backward()
    assert model.action_out_proj.weight.grad is not None
    assert model.img.stem.weight.grad is None

    # Mapping-typed observation (including all-numpy leaves) and positive_only_conditional=True
    model_pos = _build_tiny_openpi_cfg_model(
        monkeypatch,
        cfg_overrides={"positive_only_conditional": True, "unconditional_prob": 0.5},
    )
    obs_pos_only = _make_tiny_cfg_observation(batch_size=2, token_len=6)
    obs_pos_only.tokenized_negative_guidance_prompt = None
    obs_pos_only.tokenized_negative_guidance_prompt_mask = None
    obs_dict = obs_pos_only.to_dict()
    obs_dict.pop("tokenized_negative_guidance_prompt")
    obs_dict.pop("tokenized_negative_guidance_prompt_mask")
    np_obs_dict = {
        "image": {k: v.numpy() for k, v in obs_dict["image"].items()},
        "image_mask": {k: v.numpy() for k, v in obs_dict["image_mask"].items()},
        "state": obs_dict["state"].numpy(),
        "tokenized_prompt": obs_dict["tokenized_prompt"].numpy(),
        "tokenized_prompt_mask": obs_dict["tokenized_prompt_mask"].numpy(),
        "tokenized_positive_guidance_prompt": obs_dict[
            "tokenized_positive_guidance_prompt"
        ].numpy(),
        "tokenized_positive_guidance_prompt_mask": obs_dict[
            "tokenized_positive_guidance_prompt_mask"
        ].numpy(),
    }
    loss_pos, metrics_pos = model_pos(
        data={
            "observation": np_obs_dict,
            "actions": torch.randn(2, 4, 8),
            "advantage": torch.tensor([True, False]),
        },
        random_values=torch.tensor([0.9, 0.9]),
    )
    assert torch.isfinite(loss_pos)
    assert metrics_pos["positive_conditional_count"] == 1
    assert metrics_pos["negative_conditional_count"] == 0

    # Input contract validation
    with pytest.raises(ValueError, match="observation"):
        model_pos(data={"actions": torch.randn(2, 4, 8), "advantage": torch.ones(2)})
    with pytest.raises(ValueError, match="advantage"):
        model_pos(data={"observation": obs_pos_only, "actions": torch.randn(2, 4, 8)})

    # ForwardType.SFT compatibility and unsupported ForwardType rejection
    sft_loss = model_pos(
        forward_type=ForwardType.SFT,
        data={"observation": obs_pos_only, "actions": torch.randn(2, 4, 8)},
    )
    assert sft_loss.ndim == 0 and torch.isfinite(sft_loss)
    with pytest.raises(NotImplementedError):
        model_pos(forward_type=ForwardType.SAC, data={})


def test_openpi_cfg_sample_actions_and_predict_action_batch(monkeypatch):
    import dataclasses

    # Unstubbed sample_actions across both pi05=True and pi05=False backbones
    obs = _make_tiny_cfg_observation(batch_size=2, token_len=6)
    noise = torch.zeros(2, 4, 8)
    for is_pi05 in (True, False):
        real_model = _build_tiny_openpi_cfg_model(
            monkeypatch,
            num_steps=2,
            pi0_overrides={"pi05": is_pi05},
            cfg_overrides={"cfgrl_guidance_scale": 1.5, "guidance_type": "positive"},
        )
        real_out = real_model.sample_actions(obs, noise=noise)
        assert isinstance(real_out, torch.Tensor)
        assert real_out.shape == (2, 4, 8)
        assert torch.isfinite(real_out).all()
        with pytest.raises(ValueError, match="num_steps"):
            real_model.sample_actions(obs, num_steps=0, noise=noise)
        with pytest.raises(ValueError, match="num_steps"):
            real_model.sample_actions(obs, num_steps=True, noise=noise)

    model = _build_tiny_openpi_cfg_model(
        monkeypatch,
        num_steps=2,
        cfg_overrides={"cfgrl_guidance_scale": 2.0, "guidance_type": "positive"},
    )

    # Stub prefix/suffix to verify exact CFG velocity blending: v = (1-w)*v_uncond + w*v_cond
    def _fake_prefix(o):
        tag = int(o.tokenized_prompt[0, 0].item())
        return None, torch.ones(2, 1, dtype=torch.bool), (tag,)

    def _fake_suffix(o, x_t, t_tensor, kv_cache, prefix_mask):
        return torch.full((2, 4, 8), float(kv_cache[0]))

    monkeypatch.setattr(model, "build_prefix_cache", _fake_prefix)
    monkeypatch.setattr(model, "run_suffix", _fake_suffix)
    monkeypatch.setattr(model, "velocity_from_suffix", lambda s: s)

    # uncond=1, pos_cond=2, scale=2.0 -> v = (1-2)*1 + 2*2 = 3.0; 2 Euler steps dt=-0.5 -> x = -3.0
    out_pos = model.sample_actions(obs, noise=noise)
    assert isinstance(out_pos, torch.Tensor)
    assert torch.allclose(out_pos, torch.full_like(noise, -3.0))

    # negative guidance: uncond=1, neg_cond=3, scale=2.0 -> v = -1 + 6 = 5.0 -> x = -5.0
    model.cfg_cfg = dataclasses.replace(model.cfg_cfg, guidance_type="negative")
    out_neg = model.sample_actions(obs, noise=noise)
    assert torch.allclose(out_neg, torch.full_like(noise, -5.0))

    # no_guide: v = 1.0 -> x = -1.0
    model.cfg_cfg = dataclasses.replace(model.cfg_cfg, guidance_type="no_guide")
    out_none = model.sample_actions(obs, noise=noise)
    assert torch.allclose(out_none, torch.full_like(noise, -1.0))

    # End-to-end predict_action_batch via EnvIO
    model.cfg_cfg = dataclasses.replace(
        model.cfg_cfg, positive_only_conditional=False, guidance_type="positive"
    )

    class _DummyTokenizer:
        def tokenize(self, prompt, state=None):
            val = (
                2
                if "Advantage: positive" in prompt
                else 3
                if "Advantage: negative" in prompt
                else 1
            )
            return np.full(6, val, dtype=np.int64), np.ones(6, dtype=bool)

    class TokenizePrompt:
        def __init__(self, tokenizer):
            self.tokenizer = tokenizer
            self.discrete_state_input = False

    def _pack(sample):
        img = np.asarray(sample["observation/image"])
        return {
            "image": {
                "base_0_rgb": img,
                "left_wrist_0_rgb": img,
                "right_wrist_0_rgb": img,
            },
            "image_mask": {
                "base_0_rgb": np.bool_(True),
                "left_wrist_0_rgb": np.bool_(True),
                "right_wrist_0_rgb": np.bool_(True),
            },
            "state": np.zeros(8, dtype=np.float32),
            "prompt": sample["prompt"],
        }

    model.setup_transforms(
        [_pack, TokenizePrompt(_DummyTokenizer())],
        [lambda out: {"actions": np.asarray(out["actions"])[..., :7]}],
    )
    env_obs = {
        "main_images": torch.zeros(2, 14, 14, 3, dtype=torch.uint8),
        "wrist_images": None,
        "states": torch.zeros(2, 7, dtype=torch.float32),
        "task_descriptions": ["task a", "task b"],
    }
    actions, result = model.predict_action_batch(env_obs, mode="eval", noise=noise)
    assert isinstance(actions, torch.Tensor)
    assert actions.shape == (2, 4, 7)
    assert torch.allclose(actions, torch.full((2, 4, 7), -3.0))
    assert "forward_inputs" in result and "model_actions" in result


def test_openpi_cfg_factory_checkpoint_and_offline_rl_configs(
    monkeypatch, tmp_path, openwam_eval_cluster
):
    del openwam_eval_cluster
    from hydra import compose, initialize_config_dir

    from rlinf.config import validate_cfg
    from rlinf.models import get_model as registry_get_model
    from rlinf.models.embodiment import openpi as openpi_pkg
    from rlinf.models.embodiment.openpi.tasks.cfg import Pi0CFG
    from rlinf.models.embodiment.openpi.transforms import pipeline as openpi_pipeline
    from rlinf.utils.ckpt_convertor.openpi.openpi_to_openpi_pytorch import (
        new_to_old_state_dict,
    )

    assert not hasattr(SupportedModel, "CFG_MODEL")

    # Block external openpi/flax/jax to verify Pi0CFG runs purely on RLinf modules
    for mod in ("openpi", "openpi_client", "flax", "jax", "orbax"):
        monkeypatch.setitem(sys.modules, mod, None)

    source = _build_tiny_openpi_cfg_model(monkeypatch)
    torch.save(source.state_dict(), tmp_path / "full_weights.pt")

    class _DummyTokenizer:
        def tokenize(self, prompt, state=None):
            return np.ones(6, dtype=np.int64), np.ones(6, dtype=bool)

    class TokenizePrompt:
        def __init__(self):
            self.tokenizer = _DummyTokenizer()
            self.discrete_state_input = False

    monkeypatch.setattr(
        openpi_pipeline,
        "build_openpi_transforms",
        lambda *args, **kwargs: ([TokenizePrompt()], [lambda x: x]),
    )

    cfg = OmegaConf.create(
        {
            "model_type": "openpi",
            "model_path": str(tmp_path),
            "precision": None,
            "pi05": True,
            "is_lora": False,
            "load_to_device": False,
            "num_action_chunks": 4,
            "action_dim": 7,
            "num_steps": 2,
            "openpi": {
                "task": "cfg",
                "config_name": "pi05_libero",
                "model_action_dim": 8,
                "action_horizon": 4,
                "max_token_len": 6,
                "paligemma_variant": "dummy",
                "action_expert_variant": "dummy",
                "torch_compile": False,
                "action_chunk": 4,
                "action_env_dim": 7,
                "num_steps": 2,
                "train_expert_only": True,
                "cfgrl_guidance_scale": 1.5,
                "unconditional_prob": 0.1,
                "guidance_type": "positive",
                "positive_only_conditional": True,
            },
        }
    )

    loaded = registry_get_model(cfg)
    assert isinstance(loaded, Pi0CFG)
    assert loaded.cfg_cfg.cfgrl_guidance_scale == 1.5
    assert loaded.cfg_cfg.positive_only_conditional is True
    assert all(not p.requires_grad for p in loaded.img.parameters())
    assert all(p.requires_grad for p in loaded.action_out_proj.parameters())
    assert loaded.img.stem.weight.dtype == torch.float32
    assert loaded.llm.layers[0].attn.q_proj[0].weight.dtype == torch.bfloat16
    assert loaded.action_out_proj.weight.dtype == torch.float32
    torch.testing.assert_close(
        loaded.action_out_proj.weight, source.action_out_proj.weight
    )

    # Legacy paligemma_with_expert.* full_weights.pt and safetensors conversion on load
    legacy_sd = new_to_old_state_dict(source.state_dict())
    torch.save(legacy_sd, tmp_path / "full_weights.pt")
    loaded_legacy_pt = openpi_pkg.get_model(cfg)
    assert isinstance(loaded_legacy_pt, Pi0CFG)
    torch.testing.assert_close(
        loaded_legacy_pt.action_out_proj.weight, source.action_out_proj.weight
    )

    (tmp_path / "full_weights.pt").unlink()
    save_file(
        {k: v.contiguous() for k, v in legacy_sd.items()},
        str(tmp_path / "model.safetensors"),
    )
    loaded_legacy = openpi_pkg.get_model(cfg)
    assert isinstance(loaded_legacy, Pi0CFG)
    torch.testing.assert_close(
        loaded_legacy.action_out_proj.weight, source.action_out_proj.weight
    )

    # PEFT LoRA (is_lora=True) fails fast before touching checkpoint files
    lora_cfg = OmegaConf.create(
        {
            **OmegaConf.to_container(cfg),
            "is_lora": True,
            "model_path": str(tmp_path / "does_not_exist"),
        }
    )
    with pytest.raises(NotImplementedError, match="PEFT LoRA"):
        registry_get_model(lora_cfg)

    # validate_env_cfg accepts task="cfg"
    openpi_pkg.validate_env_cfg(
        cfg, "libero", {"config_name": "pi05_libero", "action_dim": 7}
    )

    # PhyAI rollout validation rejects openpi.task="cfg"
    phyai_cfg = OmegaConf.create(
        {
            "runner": {"only_eval": True},
            "env": {"eval": {"env_type": "libero"}},
            "rollout": {
                "rollout_backend": "phyai",
                "model": {
                    "model_type": "openpi",
                    "pi05": True,
                    "num_action_chunks": 5,
                    "num_steps": 5,
                    "openpi": {
                        "task": "cfg",
                        "config_name": "pi05_libero",
                    },
                },
            },
        }
    )
    with pytest.raises(AssertionError, match="rollout_backend='phyai'"):
        validate_embodied_cfg(phyai_cfg)

    # ApxInf rollout adapter rejects openpi.task="cfg" before loading the engine
    # or accepting an injected processor.
    from rlinf.models.embodiment.openpi.apxinf_adapter import OpenPIApxInfAdapter

    apxinf_cfg = OmegaConf.create(
        {
            "model_type": "openpi",
            "model_path": str(tmp_path / "does_not_exist"),
            "action_dim": 7,
            "num_action_chunks": 5,
            "openpi": {
                "task": "cfg",
                "config_name": "pi05_libero",
                "num_steps": 5,
                "noise_method": "flow_ode",
            },
            "apxinf": {
                "action_horizon": 10,
                "num_flow_steps": 5,
            },
        }
    )
    with pytest.raises(ValueError, match="ApxInf rollout does not support OpenPI CFG"):
        OpenPIApxInfAdapter(apxinf_cfg, "cpu")
    with pytest.raises(ValueError, match="ApxInf rollout does not support OpenPI CFG"):
        OpenPIApxInfAdapter(apxinf_cfg, "cpu", model=object(), processor=object())

    # Offline RL YAML configs compose and pass validate_cfg with openpi + task="cfg"
    # and OpenPI FSDP mixed precision (FP32 master weights + BF16 compute).
    def _assert_cfg_yaml(validated_cfg) -> None:
        assert validated_cfg.actor.model.model_type == "openpi"
        assert validated_cfg.actor.model.precision == "fp32"
        assert validated_cfg.actor.model.openpi.task == "cfg"
        assert validated_cfg.actor.model.openpi.embed_dtype == "bf16"
        assert validated_cfg.actor.model.openpi.action_chunk == 10
        assert validated_cfg.actor.model.openpi.num_steps == 5
        assert validated_cfg.actor.model.openpi.action_env_dim == 7
        fsdp_cfg = validated_cfg.actor.fsdp_config
        assert fsdp_cfg.sharding_strategy == "full_shard"
        assert fsdp_cfg.use_orig_params is True
        assert fsdp_cfg.gradient_checkpointing is True
        assert fsdp_cfg.gradient_checkpointing_use_reentrant is False
        assert fsdp_cfg.mixed_precision.param_dtype == "bf16"
        assert fsdp_cfg.mixed_precision.reduce_dtype == "fp32"
        assert fsdp_cfg.mixed_precision.buffer_dtype == "fp32"
        assert fsdp_cfg.mixed_precision.cast_forward_inputs is False
        assert fsdp_cfg.mixed_precision.cast_root_forward_inputs is False
        assert set(fsdp_cfg.mixed_precision_rules.keys()) == {
            "projections",
            "norms",
            "vision_embedding",
        }

    root = Path(__file__).resolve().parents[2]
    monkeypatch.setenv("REPO_PATH", str(root))
    with initialize_config_dir(
        version_base="1.1", config_dir=str(root / "examples/offline_rl/config")
    ):
        composed = compose(config_name="cfg_rl_openpi")
    _assert_cfg_yaml(validate_cfg(composed))

    for e2e_yaml in ("recap_cfg_openpi_libero", "steam_cfg_openpi_libero"):
        with initialize_config_dir(
            version_base="1.1",
            config_dir=str(root / "tests/e2e_tests/offline_rl"),
        ):
            e2e_cfg = compose(config_name=e2e_yaml)
        _assert_cfg_yaml(validate_cfg(e2e_cfg))

    monkeypatch.setenv("EMBODIED_PATH", str(root / "examples/embodiment"))
    with initialize_config_dir(
        version_base="1.1",
        config_dir=str(root / "tests/e2e_tests/evaluations"),
    ):
        eval_e2e_cfg = compose(config_name="libero_spatial_openpi_cfg_eval")
    eval_validated = validate_cfg(eval_e2e_cfg)
    assert eval_validated.rollout.model.model_type == "openpi"
    assert eval_validated.rollout.model.openpi.task == "cfg"
    assert eval_validated.rollout.model.openpi.guidance_type == "positive"
    assert eval_validated.rollout.model.openpi.cfgrl_guidance_scale == 1.5
    assert eval_validated.env.eval.total_num_envs == 2


def _make_prefix_expo_ft_case(num_candidates=3, num_edits=2):
    from rlinf.models.embodiment.modules.entropy_tunning import EntropyTemperature

    _, context, batch = _make_prefix_training_case("ac", "multi_q_mlp")
    cfg = context.cfg
    cfg.algorithm.name = "expo_ft"
    cfg.algorithm.rlt_transition_replay = False
    cfg.algorithm.reference_dropout_prob = 0.0
    cfg.algorithm.pop("actor_weight_schedule")
    cfg.algorithm.num_candidates = num_candidates
    cfg.algorithm.num_edits = num_edits
    cfg.algorithm.entropy_tuning = {"alpha_type": "exp", "initial_alpha": 1e-5}
    cfg.actor.model.actor_head = {
        "name": "residual_mlp",
        "hidden_dims": [8, 8],
        "edit_scale": 0.02,
    }
    cfg.actor.model.critic_head.num_q_heads = 4
    context.model = PrefixPolicy(
        prefix_dim=4,
        proprio_dim=3,
        action_dim=2,
        num_action_chunks=2,
        ref_num_action_chunks=3,
        actor_head_cfg=cfg.actor.model.actor_head,
        critic_head_cfg=cfg.actor.model.critic_head,
    )
    context.target_model = copy.deepcopy(context.model).requires_grad_(False)
    context.entropy_temp = EntropyTemperature(1e-5, "exp")
    context.critic_sample_generator = torch.Generator().manual_seed(7)
    for name in ("curr_obs", "next_obs"):
        batch[name]["candidates"] = torch.randn(3, num_candidates, 2, 2)
    batch["truncations"] = torch.tensor([[False, True], [False, False], [False, False]])
    batch["terminations"][2, -1] = True
    return build_prefix_off_policy_algorithm(cfg), context, batch


def test_prefix_expo_ft_actor_density_includes_tanh_and_edit_scale():
    from torch.distributions import (
        AffineTransform,
        Normal,
        TanhTransform,
        TransformedDistribution,
    )

    _, context, batch = _make_prefix_expo_ft_case()
    reference = batch["curr_obs"]["ref_chunk"][:, :2].flatten(1)
    action, actual_logp, _ = context.model(
        forward_type=ForwardType.SAC, obs=batch["curr_obs"]
    )
    edits = action - reference
    assert (edits.abs() <= 0.02 + 1e-6).all()
    distribution = TransformedDistribution(
        Normal(torch.zeros_like(edits), torch.full_like(edits, math.exp(-1.5))),
        [TanhTransform(), AffineTransform(0, 0.02)],
    )
    torch.testing.assert_close(
        actual_logp, distribution.log_prob(edits), atol=3e-5, rtol=3e-5
    )
    mean, _, _ = context.model(
        forward_type=ForwardType.SAC, obs=batch["curr_obs"], deterministic=True
    )
    torch.testing.assert_close(mean, reference)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_prefix_expo_ft_chunk_target_uses_independent_pair_and_bootstraps_timeout(
    dtype,
):
    algorithm, context, batch = _make_prefix_expo_ft_case(num_edits=0)
    context.model.to(dtype)
    context.target_model.to(dtype)
    batch["actions"] = batch["actions"].to(dtype)
    for key in ("curr_obs", "next_obs"):
        batch[key] = {name: value.to(dtype) for name, value in batch[key].items()}
    biases = torch.tensor([1.0, 3.0, 10.0, 11.0])
    with torch.no_grad():
        for index, head in enumerate(context.target_model.q_head.q_head.qs):
            for parameter in head.parameters():
                parameter.zero_()
            head.net[-1].bias.fill_(biases[index])
    rng = torch.Generator().manual_seed(7)
    select_value = biases[torch.randperm(4, generator=rng)[:2]].min()
    backup_value = biases[torch.randperm(4, generator=rng)[:2]].min()
    assert select_value != backup_value
    target = batch["rewards"].sum(-1, keepdim=True)
    target[:2] += 0.9 * backup_value
    values = context.model(
        forward_type=ForwardType.SAC_Q,
        obs=batch["curr_obs"],
        actions=batch["actions"],
    )
    loss, metrics = algorithm.critic_loss(context, batch)
    torch.testing.assert_close(loss, (values - target).square().mean())
    assert metrics["target_q"] == pytest.approx(target.mean().item())
    loss.backward()
    assert all(
        parameter.grad is None for parameter in context.model.actor_head.parameters()
    )
    assert all(
        parameter.grad is None for parameter in context.target_model.parameters()
    )
    assert all(
        parameter.grad is not None for parameter in context.model.q_head.parameters()
    )


def test_prefix_expo_ft_actor_and_alpha_condition_on_executed_action():
    algorithm, context, batch = _make_prefix_expo_ft_case()
    references = []
    handle = context.model.actor_head.register_forward_pre_hook(
        lambda module, args: references.append(args[1].detach().clone())
    )
    loss, entropy, metrics = algorithm.actor_loss(context, batch)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(entropy)
    assert "q_pi" in metrics
    context.model.zero_grad(set_to_none=True)
    alpha_loss = algorithm.alpha_loss(context, batch)
    alpha_loss.backward()
    handle.remove()
    for reference in references:
        torch.testing.assert_close(reference, batch["actions"])
    assert len(references) == 2
    assert all(parameter.grad is None for parameter in context.model.parameters())
    torch.testing.assert_close(
        context.entropy_temp.base_alpha.grad, alpha_loss.detach()
    )
    assert algorithm.target_entropy == pytest.approx(4 * (math.log(0.02) - 0.5))


def test_prefix_expo_ft_weights_entropy_by_environment():
    from rlinf.models.embodiment.modules.entropy_tunning import EntropyTemperature

    algorithm, context, batch = _make_prefix_expo_ft_case()
    batch["env_index"] = torch.tensor([1, 0, 1])
    context.entropy_temp = EntropyTemperature(1.0, "exp", num_temperatures=2)
    with torch.no_grad():
        context.entropy_temp.base_alpha.copy_(torch.tensor([1.0, 2.0]).log())
        rng = torch.get_rng_state()
        obs = {**batch["curr_obs"], "ref_chunk": batch["actions"]}
        _, log_prob, _ = context.model(forward_type=ForwardType.SAC, obs=obs)
        log_prob = log_prob.sum(-1)

    torch.set_rng_state(rng)
    _, _, metrics = algorithm.actor_loss(context, batch)
    weights = torch.tensor([2.0, 1.0, 2.0])
    assert metrics["weighted_entropy"] == pytest.approx(
        (weights * log_prob).mean().item()
    )

    torch.set_rng_state(rng)
    loss = algorithm.alpha_loss(context, batch)
    loss.backward()
    per_sample = -weights * (log_prob + algorithm.target_entropy) / len(weights)
    expected = torch.stack([per_sample[1], per_sample[0] + per_sample[2]])
    torch.testing.assert_close(context.entropy_temp.base_alpha.grad, expected)


def test_prefix_expo_ft_rollout_selection_matches_training_target_selection():
    from rlinf.algorithms.prefix_off_policy.base import rollout_actor_target_critic

    algorithm, context, batch = _make_prefix_expo_ft_case()
    with torch.no_grad():
        for parameter in context.target_model.q_head.parameters():
            parameter.add_(0.1)
    rollout = copy.deepcopy(context.model)
    state = rollout_actor_target_critic(
        context.model.state_dict(), context.target_model.state_dict()
    )
    rollout.load_state_dict(state)
    for key, value in rollout.state_dict().items():
        expected = (
            context.target_model.state_dict()[key]
            if key.startswith("q_head.")
            else context.model.state_dict()[key]
        )
        torch.testing.assert_close(value, expected)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        expected, indices = algorithm.select_actions(
            context.model, context.target_model, batch["next_obs"]
        )
        torch.manual_seed(123)
        action, result = algorithm.predict_action_batch(
            rollout, batch["next_obs"], mode="eval"
        )
    torch.testing.assert_close(action.flatten(1), expected)
    torch.testing.assert_close(
        result["forward_inputs"]["expo_ft_selected_index"], indices
    )


@pytest.mark.parametrize(
    "path,value,match",
    [
        ("algorithm.num_candidates", 0, "positive integer"),
        ("algorithm.num_edits", 4, "num_edits"),
        ("algorithm.backup_entropy", True, "backup_entropy"),
        ("algorithm.rlt_transition_replay", True, "rlt_transition_replay"),
        ("algorithm.actor_agg_q", "min", "actor_agg_q"),
        ("actor.model.critic_head.name", "cross_q_mlp", "CrossQ"),
        ("actor.model.actor_head.name", "fixed_std_mlp", "bounded residual"),
        ("algorithm.entropy_tuning.target_entropy", 0.0, "target_entropy"),
        ("actor.model.actor_head.edit_scale", 0.0, "strictly positive"),
    ],
)
def test_prefix_expo_ft_rejects_incompatible_settings(path, value, match):
    _, context, _ = _make_prefix_expo_ft_case()
    OmegaConf.update(context.cfg, path, value)
    with pytest.raises(ValueError, match=match):
        build_prefix_off_policy_algorithm(context.cfg)


def test_prefix_expo_ft_fsdp_cpu_losses_and_rollout_export(tmp_path):
    import torch.distributed as dist
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    from rlinf.algorithms.prefix_off_policy.base import rollout_actor_target_critic

    if not dist.is_available() or not dist.is_gloo_available() or dist.is_initialized():
        pytest.skip("Requires an isolated CPU Gloo process group")
    dist.init_process_group(
        "gloo", init_method=(tmp_path / "expo_ft-store").as_uri(), rank=0, world_size=1
    )
    try:
        algorithm, context, batch = _make_prefix_expo_ft_case()
        context.model = FSDP(
            context.model, device_id=torch.device("cpu"), use_orig_params=True
        )
        context.target_model = FSDP(
            context.target_model, device_id=torch.device("cpu"), use_orig_params=True
        )
        loss, _ = algorithm.critic_loss(context, batch)
        loss.backward()
        context.model.zero_grad(set_to_none=True)
        actor_loss, _, _ = algorithm.actor_loss(context, batch)
        actor_loss.backward()
        alpha_loss = algorithm.alpha_loss(context, batch)
        alpha_loss.backward()
        assert torch.isfinite(actor_loss) and torch.isfinite(alpha_loss)
        state = rollout_actor_target_critic(
            context.model.state_dict(), context.target_model.state_dict()
        )
        assert any(key.startswith("q_head.") for key in state)
    finally:
        dist.destroy_process_group()


def test_prefix_expo_ft_config_builds_native_components(monkeypatch):
    from rlinf.models.embodiment.mlp_policy.prefix_mlp_policy import (
        get_model as get_prefix_model,
    )

    cfg = _compose_prefix_config(
        monkeypatch,
        "examples/embodiment/config",
        "maniskill_prefix_expo_ft_openpi_pi05_async",
    )
    assert dict(cfg.cluster.component_placement) == {
        "actor": "0-0",
        "env": "1-1",
        "rollout": "1-1",
    }
    cfg.cluster.component_placement = {"actor,env,rollout": "0"}
    validate_embodied_cfg(cfg)
    algorithm = build_prefix_off_policy_algorithm(cfg)
    policy = get_prefix_model(cfg.actor.model)
    assert algorithm.num_candidates == algorithm.num_edits == 8
    assert policy.flat_action_dim == 80
    assert algorithm.target_entropy == pytest.approx(80 * (math.log(0.02) - 0.5))
    assert cfg.rollout.prefix_feature_model.prefix.pool == "masked_mean"
    assert not cfg.rollout.prefix_feature_model.openpi.use_rlt
    assert cfg.rollout.policy_routing == "full_task"
    assert not cfg.env.eval.use_fixed_reset_state_ids
    assert cfg.env.eval.video_cfg.save_video


def test_prefix_expo_ft_feature_runtime_preserves_candidate_horizon():
    from rlinf.algorithms.prefix_off_policy.rollout import PrefixRolloutRuntime
    from rlinf.algorithms.prefix_off_policy.transition import (
        extract_prefix_obs_from_forward_inputs,
    )
    from rlinf.data.schema.embodied_types import PolicyInput

    _, context, _ = _make_prefix_expo_ft_case()
    context.cfg.env = {"train": {"env_type": "maniskill_rlt"}}
    context.cfg.rollout = {"policy_routing": "full_task"}

    class ExternalFeatureAdapter:
        z_dim = 4

        def extract_prefix_obs(self, obs, *, num_candidates=None):
            batch = obs["states"].shape[0]
            proposals = (
                torch.arange(num_candidates, dtype=torch.float32)[None, :, None, None]
                .expand(batch, -1, 3, 2)
                .clone()
            )
            return {
                "z_rl": torch.zeros(batch, 4),
                "proprio": obs["states"],
                "ref_chunk": proposals[:, 0],
                "candidates": proposals,
            }

    runtime = PrefixRolloutRuntime(context.cfg, context.model, ExternalFeatureAdapter())
    actions, result = runtime.predict(
        PolicyInput(obs={"states": torch.zeros(2, 3)}), mode="eval"
    )
    assert actions.shape == (2, 2, 2)
    obs = extract_prefix_obs_from_forward_inputs(
        result["forward_inputs"], transition=True
    )
    assert obs["candidates"].shape == (2, 3, 2, 2)
    torch.testing.assert_close(obs["candidates"][:, 0], obs["ref_chunk"][:, :2])


@pytest.mark.parametrize(
    "version,mode,active",
    [(19, "train", False), (20, "train", True), (0, "eval", True)],
)
def test_prefix_expo_ft_full_task_route_respects_warmup(version, mode, active):
    from rlinf.algorithms.prefix_off_policy.route import (
        PrefixRouteContext,
        build_prefix_route,
    )

    _, context, _ = _make_prefix_expo_ft_case()
    context.cfg.algorithm.rlt_schedule = {
        "enable": True,
        "warmup_post_collect_updates": 20,
    }
    context.cfg.rollout = {"policy_routing": "full_task"}
    route = build_prefix_route(context.cfg)
    student = torch.ones(2, 2, 2)
    output = route.route(
        PrefixRouteContext(
            env_obs={},
            rlt_obs={"ref_chunk": torch.zeros(2, 3, 2)},
            student_actions=student,
            result={"forward_inputs": {}},
            mode=mode,
            version=version,
        )
    )
    torch.testing.assert_close(
        output.actions, student if active else torch.zeros_like(student)
    )
    torch.testing.assert_close(
        output.result["forward_inputs"]["action"], output.actions.flatten(1)
    )
    assert output.result["forward_inputs"]["record_transition"].all()


@pytest.mark.parametrize(
    "rollout_config",
    [{"routing_gate": {"enable": True}}, {"expert_model": {"model_type": "openpi"}}],
)
def test_prefix_full_task_route_rejects_competing_routes(rollout_config):
    from rlinf.algorithms.prefix_off_policy.route import build_prefix_route

    cfg = OmegaConf.create(
        {"algorithm": {}, "rollout": {"policy_routing": "full_task", **rollout_config}}
    )
    with pytest.raises(ValueError, match="disabled routing gate"):
        build_prefix_route(cfg)


def test_prefix_expo_ft_eval_runtime_without_training_config():
    from rlinf.algorithms.prefix_off_policy.rollout import PrefixRolloutRuntime

    _, context, batch = _make_prefix_expo_ft_case()
    cfg = context.cfg
    cfg.runner = {"only_eval": True}
    cfg.rollout = {"model": cfg.actor.model, "policy_routing": "full_task"}
    del cfg.actor
    del cfg.algorithm.entropy_tuning
    OmegaConf.set_struct(cfg, True)
    runtime = PrefixRolloutRuntime(cfg, context.model, None)
    actions, _ = runtime.algorithm.predict_action_batch(
        context.model, batch["curr_obs"], mode="eval"
    )
    assert actions.shape == (3, 2, 2)


def test_prefix_eval_runtime_without_algorithm():
    from rlinf.algorithms.prefix_off_policy.rollout import PrefixRolloutRuntime

    cfg = OmegaConf.create(
        {"runner": {"only_eval": True}, "rollout": {"policy_routing": "full_task"}}
    )
    OmegaConf.set_struct(cfg, True)
    assert PrefixRolloutRuntime(cfg, None, None).algorithm is None


@pytest.mark.parametrize("key", ["alpha_type", "initial_alpha"])
def test_prefix_expo_ft_requires_explicit_training_temperature(key):
    _, context, _ = _make_prefix_expo_ft_case()
    del context.cfg.algorithm.entropy_tuning[key]
    with pytest.raises(ValueError, match=key):
        build_prefix_off_policy_algorithm(context.cfg)


def test_prefix_expo_ft_exported_checkpoint_uses_target_critic(tmp_path):
    from toolkits.rlt.export_expo_ft_checkpoint import export_expo_ft_checkpoint

    online = {"actor_head.bias": torch.ones(2), "q_head.bias": torch.zeros(2)}
    target = {"actor_head.bias": torch.zeros(2), "q_head.bias": torch.ones(2)}
    (tmp_path / "model_state_dict").mkdir()
    (tmp_path / "sac_components/target_model").mkdir(parents=True)
    torch.save(online, tmp_path / "model_state_dict/full_weights.pt")
    torch.save(target, tmp_path / "sac_components/target_model/checkpoint_rank_0.pt")
    weights = torch.load(export_expo_ft_checkpoint(tmp_path), weights_only=True)
    torch.testing.assert_close(weights["actor_head.bias"], online["actor_head.bias"])
    torch.testing.assert_close(weights["q_head.bias"], target["q_head.bias"])


@pytest.mark.parametrize("space", [None, "environment", "normalized_model"])
@pytest.mark.parametrize("action_chunk", [None, 2])
def test_openpi_prefix_action_coordinates(space, action_chunk):
    from rlinf.models.embodiment.openpi.prefix import OpenPiPrefixMixin
    from rlinf.models.embodiment.openpi.rlt_config import build_rlt_config

    cfg = OmegaConf.create({"prefix": {"action_space": space}, "openpi": {}})
    adapter = OpenPiPrefixMixin()
    adapter.rlt_cfg = build_rlt_config(cfg.openpi, parent_cfg=cfg)
    adapter.action_env_dim = 2
    adapter.action_chunk = action_chunk
    adapter.output_transform = lambda data: {
        "actions": data["actions"][:, :action_chunk, :2] * 3 + 1
    }
    actions = torch.randn(3, 5, 32)
    expected = actions[:, :action_chunk, :2]
    if space != "normalized_model":
        expected = expected * 3 + 1
    torch.testing.assert_close(
        adapter.prefix_action_chunk(actions, torch.zeros(3, 32)), expected
    )


def test_openpi_prefix_rejects_unknown_action_coordinates():
    from rlinf.models.embodiment.openpi.rlt_config import build_rlt_config

    cfg = OmegaConf.create(
        {"prefix": {"action_space": "physical_meters"}, "openpi": {}}
    )
    with pytest.raises(ValueError, match="prefix.action_space"):
        build_rlt_config(cfg.openpi, parent_cfg=cfg)


def test_openpi_builtin_transforms_configs_and_download(tmp_path, monkeypatch):
    from rlinf.models.embodiment.openpi.dataconfig import (
        _CONFIGS_DICT,
        get_openpi_config,
    )
    from rlinf.models.embodiment.openpi.dataconfig.base import load_norm_stats
    from rlinf.models.embodiment.openpi.modules import model as rlinf_model
    from rlinf.models.embodiment.openpi.pi0_config import Pi0Config
    from rlinf.models.embodiment.openpi.transforms import (
        core as rlinf_transforms,
    )
    from rlinf.models.embodiment.openpi.transforms import (
        download as rlinf_download,
    )
    from rlinf.models.embodiment.openpi.transforms import (
        normalize as rlinf_normalize,
    )
    from rlinf.models.embodiment.openpi.transforms.pipeline import (
        build_openpi_transforms,
        split_short_memory_transforms,
    )

    # Flatten/unflatten & repack
    nested = {
        "observation": {
            "images": {"top": np.zeros((4, 4, 3), dtype=np.uint8)},
            "state": np.arange(7, dtype=np.float32),
        },
        "action": np.ones((4, 7), dtype=np.float32),
    }
    flat = rlinf_transforms.flatten_dict(nested)
    assert set(flat) == {"observation/images/top", "observation/state", "action"}
    assert np.array_equal(
        rlinf_transforms.unflatten_dict(flat)["observation"]["state"],
        nested["observation"]["state"],
    )
    repacked = rlinf_transforms.RepackTransform(
        {"cam": "observation/images/top", "actions": "action"}
    )(nested)
    assert np.array_equal(repacked["actions"], nested["action"])

    # RunningStats, norm_stats I/O, z-score/quantile Normalize & DeltaActions roundtrip
    rng = np.random.default_rng(0)
    running = rlinf_normalize.RunningStats()
    for _ in range(4):
        running.update(rng.normal(size=(32, 7)))
    st = running.get_statistics()
    stats = {"state": st, "actions": st}
    rlinf_normalize.save(tmp_path / "physical-intelligence" / "libero", stats)
    loaded = load_norm_stats(tmp_path, "physical-intelligence/libero")
    assert np.allclose(loaded["state"].mean, st.mean)
    assert np.allclose(loaded["state"].q99, st.q99)

    sample = {
        "state": np.linspace(-0.5, 0.5, 7, dtype=np.float32),
        "actions": np.linspace(-0.4, 0.4, 28, dtype=np.float32).reshape(4, 7),
    }
    for use_quantiles in (False, True):
        enc = rlinf_transforms.Normalize(stats, use_quantiles=use_quantiles)(
            dict(sample)
        )
        dec = rlinf_transforms.Unnormalize(stats, use_quantiles=use_quantiles)(
            dict(enc)
        )
        assert np.allclose(dec["state"], sample["state"], atol=1e-5)
        assert np.allclose(dec["actions"], sample["actions"], atol=1e-5)

    mask = rlinf_transforms.make_bool_mask(6, -1)
    assert mask == (True, True, True, True, True, True, False)
    delta = rlinf_transforms.DeltaActions(mask)(
        {"state": sample["state"].copy(), "actions": sample["actions"].copy()}
    )
    assert np.allclose(delta["actions"][:, 6], sample["actions"][:, 6])
    assert np.allclose(
        rlinf_transforms.AbsoluteActions(mask)(delta)["actions"], sample["actions"]
    )

    # PromptFromLeRobotTask handles both LeRobot v2 dicts and v3 DataFrames.
    assert (
        rlinf_transforms.PromptFromLeRobotTask({0: "pick cube"})({"task_index": 0})[
            "prompt"
        ]
        == "pick cube"
    )
    try:
        import pandas as pd
    except ImportError:
        pd = None
    if pd is not None:
        v3_tasks = pd.DataFrame({"task_index": [1]}, index=["open drawer"])
        assert (
            rlinf_transforms.PromptFromLeRobotTask(v3_tasks)({"task_index": 1})[
                "prompt"
            ]
            == "open drawer"
        )

    # Lazy sentencepiece import: missing sentencepiece only fails on instantiation.
    from rlinf.models.embodiment.openpi.transforms import tokenizer as rlinf_tokenizer

    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "sentencepiece", None)
        with pytest.raises(ImportError, match="openpi.txt"):
            rlinf_tokenizer.PaligemmaTokenizer(max_len=48)

    # Registry & pipeline split (with stubbed tokenizer so fresh CI needs no GCS/cache)
    _stub_openpi_tokenizer(monkeypatch)
    assert _CONFIGS_DICT
    for name in _CONFIGS_DICT:
        cfg = get_openpi_config(name)
        assert cfg.name == name and isinstance(cfg.model, Pi0Config)
        assert cfg.model.model_type in (
            rlinf_model.ModelType.PI0,
            rlinf_model.ModelType.PI05,
        )
    in_tf, out_tf = build_openpi_transforms(str(tmp_path), "pi05_libero")
    frame_tf, sample_tf = split_short_memory_transforms(in_tf)
    assert callable(frame_tf) and callable(sample_tf) and len(out_tf) > 0

    # Download symlink outside cache_dir & missing filelock ImportError
    cache_root = tmp_path / "openpi_cache"
    target = tmp_path / "external_tok.model"
    target.write_bytes(b"tok")
    link = cache_root / "big_vision" / "paligemma_tokenizer.model"
    link.parent.mkdir(parents=True)
    link.symlink_to(target)
    monkeypatch.setenv("OPENPI_DATA_HOME", str(cache_root))
    assert (
        rlinf_download.maybe_download("gs://big_vision/paligemma_tokenizer.model")
        == target.resolve()
    )
    monkeypatch.setitem(sys.modules, "filelock", None)
    with pytest.raises(ImportError, match="filelock"):
        rlinf_download.maybe_download("gs://big_vision/missing_asset.bin")


def test_standalone_openpi_eval_policy_without_external_openpi(tmp_path, monkeypatch):
    for mod in ("openpi", "openpi_client", "flax", "jax", "orbax"):
        monkeypatch.setitem(sys.modules, mod, None)
    _stub_openpi_tokenizer(monkeypatch)

    from rlinf.models.embodiment.openpi.dataconfig import get_openpi_config
    from rlinf.models.embodiment.openpi.transforms import normalize as rlinf_normalize
    from toolkits.standalone_eval_scripts import openpi as standalone_openpi

    class _DummyPi0:
        def __init__(self, config):
            self.action_horizon = config.action_horizon
            self.action_dim = config.action_dim
            self.selected_precision = None
            self.seen_sample_kwargs = None

        def to_bfloat16_for_selected_params(self, precision: str):
            self.selected_precision = precision

        def to(self, device=None):
            return self

        def eval(self):
            return self

        def sample_actions(self, observation, **kwargs):
            self.seen_sample_kwargs = kwargs
            assert observation.state.shape[0] == 1
            return torch.zeros(
                (1, self.action_horizon, self.action_dim), dtype=torch.float32
            )

    train_cfg = get_openpi_config("pi05_libero")
    dummy_model = _DummyPi0(train_cfg.model)
    load_calls = []
    monkeypatch.setattr(standalone_openpi, "Pi0", lambda config: dummy_model)
    monkeypatch.setattr(
        standalone_openpi,
        "load_full_weights",
        lambda model, path, *, expect_rlt: load_calls.append((path, expect_rlt)),
    )

    stats = {
        k: rlinf_normalize.NormStats(
            mean=np.zeros((d,), dtype=np.float64),
            std=np.ones((d,), dtype=np.float64),
            q01=-np.ones((d,), dtype=np.float64),
            q99=np.ones((d,), dtype=np.float64),
        )
        for k, d in (("state", 8), ("actions", 7))
    }
    rlinf_normalize.save(tmp_path / "physical-intelligence" / "libero", stats)
    weight_file = tmp_path / "full_weights.pt"
    weight_file.write_bytes(b"")

    policy = standalone_openpi.create_trained_policy(
        train_cfg,
        weight_file,
        sample_kwargs={"num_steps": 5},
        pytorch_device="cpu",
    )
    assert load_calls == [(weight_file.resolve(), False)]
    assert dummy_model.selected_precision == "bfloat16"
    policy.reset()

    obs = {
        "observation/image": np.zeros((224, 224, 3), dtype=np.uint8),
        "observation/wrist_image": np.zeros((224, 224, 3), dtype=np.uint8),
        "observation/state": np.zeros((8,), dtype=np.float32),
        "prompt": "pick up the bowl",
    }
    out = policy.infer(obs)
    assert dummy_model.seen_sample_kwargs == {"num_steps": 5}
    assert out["actions"].shape == (train_cfg.model.action_horizon, 7)
    assert "prompt" in obs
