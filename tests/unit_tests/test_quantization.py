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

"""CPU tests for the actor FP8 config, Linear selection, and conversion postconditions."""

import copy
import logging
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch import nn

import rlinf.utils.quantization as quantization
from rlinf.models.embodiment.lingbotvlav2.fp8 import (
    LingbotFP8Model,
    compute_grouped_moe,
)
from rlinf.utils.quantization import (
    DEFAULT_IGNORED_MODULES,
    ActorFP8Config,
    apply_fp8_quantization,
    normalize_fp8_config,
    parse_fp8_config,
    select_fp8_linears,
)


class _FakeQuantLinear(nn.Linear):
    """CPU stand-in for a vendor-swapped Linear that keeps the master Parameter."""

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return super().forward(input)


def _build_tiny_actor() -> nn.Module:
    model = nn.Module()
    block = nn.Module()
    attn = nn.Module()
    attn.q_proj = nn.Linear(32, 64, bias=True)
    attn.k_proj = nn.Linear(32, 12, bias=False)
    attn.o_proj = nn.Linear(64, 32, bias=True)
    block.self_attn = attn
    mlp = nn.Module()
    mlp.gate = nn.Linear(32, 4, bias=False)
    mlp.experts = nn.ModuleList([nn.Linear(32, 64, bias=False)])
    shared = nn.Module()
    shared.gate_proj = nn.Linear(32, 64, bias=True)
    mlp.shared_expert = shared
    mlp.shared_expert_gate = nn.Linear(32, 1, bias=False)
    block.mlp = mlp
    norm = nn.Module()
    norm.gamma = nn.Linear(32, 32, bias=False)
    block.input_layernorm = norm
    value_head = nn.Module()
    value_head.mlp = nn.Sequential(nn.Linear(32, 64, bias=True))
    block.value_head = value_head
    block.action_out_proj = nn.Linear(64, 16, bias=False)
    block.state_proj = nn.Linear(32, 16, bias=False)
    model.layers = nn.ModuleList([block])
    return model.to(torch.bfloat16)


def _build_blockwise_actor() -> nn.Module:
    model = nn.Module()
    model.block = nn.Module()
    model.block.aligned = nn.Linear(128, 256, bias=False)
    model.block.with_bias = nn.Linear(128, 256, bias=True)
    model.block.unaligned = nn.Linear(64, 128, bias=False)
    return model.to(torch.bfloat16)


def _set_submodule(model: nn.Module, path: str, replacement: nn.Module) -> None:
    parent_path, _, attribute = path.rpartition(".")
    parent = model.get_submodule(parent_path) if parent_path else model
    setattr(parent, attribute, replacement)


def _install_fake_backend(monkeypatch, mode: str = "ok") -> dict:
    calls: dict = {}

    def fake_loader(config: ActorFP8Config):
        calls["actor_config"] = config
        sentinel = object()
        calls["vendor_config"] = sentinel

        def fake_quantize(model, vendor_config, *, filter_fn):
            calls["vendor_config_seen"] = vendor_config
            calls["converted_paths"] = []
            for path, module in list(model.named_modules()):
                if not isinstance(module, nn.Linear) or not filter_fn(module, path):
                    continue
                calls["converted_paths"].append(path)
                if mode == "noop":
                    continue
                replacement = _FakeQuantLinear(
                    module.in_features,
                    module.out_features,
                    bias=module.bias is not None,
                )
                if mode == "replace_weight":
                    replacement.weight = nn.Parameter(module.weight.detach().clone())
                    replacement.bias = module.bias
                elif mode == "drop_bias":
                    replacement.weight = module.weight
                    replacement.bias = None
                else:
                    replacement.weight = module.weight
                    replacement.bias = module.bias
                    if mode == "extra_parameter":
                        replacement.register_parameter(
                            "extra", nn.Parameter(torch.zeros(1))
                        )
                _set_submodule(model, path, replacement)

        return fake_quantize, sentinel

    monkeypatch.setattr(quantization, "_load_torchao_ascend_fp8_backend", fake_loader)
    return calls


def test_fp8_config_defaults_and_normalization():
    assert normalize_fp8_config(None) is None
    disabled = normalize_fp8_config({})
    assert disabled["enable"] is False
    assert disabled["backend"] == "torchao_ascend"
    assert disabled["recipe"] == "rowwise"
    assert disabled["dense"]["enable"] is True
    assert disabled["dense"]["ignored_modules"] == list(DEFAULT_IGNORED_MODULES)
    assert disabled["dense"]["apply_modules"] == []
    assert disabled["moe"] == {"enable": False}
    assert disabled["log_stats"] is True

    enabled = normalize_fp8_config(
        {
            "enable": True,
            "recipe": "blockwise",
            "dense": {
                "apply_modules": ["*layers.*.self_attn.*"],
                "ignored_modules": ["*o_proj"],
                "min_in_features": 128,
                "min_out_features": 256,
            },
            "log_stats": False,
        }
    )
    assert enabled["recipe"] == "blockwise"
    assert enabled["dense"]["apply_modules"] == ["*layers.*.self_attn.*"]
    assert enabled["dense"]["ignored_modules"] == ["*o_proj"]
    assert enabled["dense"]["min_in_features"] == 128
    assert enabled["dense"]["min_out_features"] == 256
    assert enabled["log_stats"] is False


def test_fp8_config_allows_grouped_moe():
    normalized = normalize_fp8_config(
        {"enable": True, "dense": {"enable": False}, "moe": {"enable": True}}
    )
    assert normalized["moe"] == {"enable": True}
    assert normalized["dense"]["enable"] is False


@pytest.mark.parametrize(
    ("raw", "error", "match"),
    [
        ({"unknown": True}, ValueError, "Unknown actor.fp8 key"),
        ({"backend": "other"}, ValueError, "backend must be"),
        ({"recipe": "int4"}, ValueError, "recipe must be"),
        ({"enable": "yes"}, ValueError, "enable must be a boolean"),
        ({"dense": {"unknown": 1}}, ValueError, "Unknown actor.fp8.dense key"),
        ({"dense": {"enable": 1}}, ValueError, "dense.enable must be a boolean"),
        ({"dense": {"apply_modules": "*"}}, ValueError, "must be a sequence"),
        ({"dense": {"ignored_modules": [""]}}, ValueError, "non-empty strings"),
        (
            {"dense": {"min_in_features": -1}},
            ValueError,
            "dense.min_in_features must be a non-negative integer",
        ),
        (
            {"dense": {"min_out_features": True}},
            ValueError,
            "dense.min_out_features must be a non-negative integer",
        ),
        ({"moe": {"recipe": "rowwise"}}, ValueError, "Unknown actor.fp8.moe key"),
        ({"moe": {"enable": "no"}}, ValueError, "moe.enable must be a boolean"),
        (
            {"enable": True, "recipe": "blockwise", "moe": {"enable": True}},
            NotImplementedError,
            "supports only recipe='rowwise'",
        ),
        (
            {"enable": True, "dense": {"enable": False}},
            ValueError,
            "requires actor.fp8.dense.enable=true",
        ),
    ],
)
def test_fp8_config_rejects_invalid_values(raw, error, match):
    with pytest.raises(error, match=match):
        parse_fp8_config(raw)


def test_example_fp8_config_matches_default_dense_filter():
    config_path = (
        Path(__file__).resolve().parents[2]
        / "examples/embodiment/config/libero_10_grpo_lingbotvlav2_fp8.yaml"
    )
    cfg = OmegaConf.load(config_path)
    normalized = normalize_fp8_config(
        OmegaConf.to_container(cfg.actor.fp8, resolve=False)
    )
    assert normalized == normalize_fp8_config({"enable": True, "moe": {"enable": True}})


@pytest.mark.parametrize("recipe", ["hifloat8", "mxfp8"])
def test_additional_recipe_configs_normalize(recipe):
    normalized = normalize_fp8_config({"enable": True, "recipe": recipe})
    assert normalized["recipe"] == recipe
    assert parse_fp8_config({"recipe": recipe}).alignment == 32


def test_linear_selection_rowwise_and_skip_reasons():
    model = _build_tiny_actor()
    config = parse_fp8_config({"enable": True})
    selection = select_fp8_linears(model, config)
    assert list(selection.selected) == [
        "layers.0.self_attn.q_proj",
        "layers.0.self_attn.o_proj",
        "layers.0.mlp.shared_expert.gate_proj",
    ]
    assert selection.linear_candidates == 11
    assert selection.skipped == {"ignored": 7, "unaligned_16": 1}
    assert selection.selected_weight_numel == 32 * 64 + 64 * 32 + 32 * 64


def test_linear_selection_whitelist_and_dimension_thresholds():
    model = _build_tiny_actor()
    whitelist = parse_fp8_config(
        {
            "dense": {
                "apply_modules": ["*self_attn.q_proj", "*shared_expert.gate_proj"],
            }
        }
    )
    selection = select_fp8_linears(model, whitelist)
    assert list(selection.selected) == [
        "layers.0.self_attn.q_proj",
        "layers.0.mlp.shared_expert.gate_proj",
    ]
    assert selection.skipped["outside_apply_modules"] == 2

    by_in = select_fp8_linears(
        model, parse_fp8_config({"dense": {"min_in_features": 64}})
    )
    assert list(by_in.selected) == ["layers.0.self_attn.o_proj"]
    assert by_in.skipped["below_min_in_features"] == 3

    by_out = select_fp8_linears(
        model, parse_fp8_config({"dense": {"min_out_features": 64}})
    )
    assert list(by_out.selected) == [
        "layers.0.self_attn.q_proj",
        "layers.0.mlp.shared_expert.gate_proj",
    ]
    assert by_out.skipped["below_min_out_features"] == 2


def test_linear_selection_blockwise_bias_and_alignment():
    model = _build_blockwise_actor()
    textual = select_fp8_linears(model, parse_fp8_config({"recipe": "blockwise"}))
    assert list(textual.selected) == ["block.aligned"]
    assert textual.skipped == {"blockwise_bias": 1, "unaligned_128": 1}


@pytest.mark.parametrize("recipe", ["hifloat8", "mxfp8"])
def test_linear_selection_hi_and_mx_alignment(recipe):
    model = _build_tiny_actor()
    selection = select_fp8_linears(model, parse_fp8_config({"recipe": recipe}))
    assert list(selection.selected) == [
        "layers.0.self_attn.q_proj",
        "layers.0.self_attn.o_proj",
        "layers.0.mlp.shared_expert.gate_proj",
    ]
    assert selection.skipped == {"ignored": 7, "unaligned_32": 1}


def test_linear_selection_rejects_custom_forward_and_root_linear():
    class _CustomLinear(nn.Linear):
        def forward(self, input):
            return super().forward(input)

    model = nn.Module()
    model.custom = _CustomLinear(32, 64)
    model.plain = nn.Linear(32, 64)
    model.plain.forward = lambda input: nn.functional.linear(input, model.plain.weight)
    selection = select_fp8_linears(model, parse_fp8_config({}))
    assert not selection.selected
    assert selection.skipped == {"custom_linear_forward": 2}
    root = select_fp8_linears(nn.Linear(32, 64), parse_fp8_config({}))
    assert not root.selected
    assert root.skipped == {"root_linear": 1}


def test_apply_fp8_disabled_is_strict_noop(monkeypatch):
    model = _build_tiny_actor()
    names_before = [name for name, _ in model.named_parameters()]
    types_before = [type(module) for module in model.modules()]

    def fail_loader(config):
        raise AssertionError("disabled FP8 must not import or invoke torchao")

    monkeypatch.setattr(quantization, "_load_torchao_ascend_fp8_backend", fail_loader)
    assert apply_fp8_quantization(model, {}) is None
    assert apply_fp8_quantization(model, {"fp8": {"enable": False}}) is None
    assert [name for name, _ in model.named_parameters()] == names_before
    assert [type(module) for module in model.modules()] == types_before


def test_apply_fp8_rowwise_preserves_inventory_and_state_dict_roundtrip(
    monkeypatch, caplog
):
    model = _build_tiny_actor()
    state_before = {
        name: tensor.detach().clone() for name, tensor in model.state_dict().items()
    }
    names_before = [name for name, _ in model.named_parameters()]
    original_weights = {
        name: module.weight
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear)
    }
    calls = _install_fake_backend(monkeypatch)
    logger = logging.getLogger("test.fp8")
    with caplog.at_level(logging.INFO, logger="test.fp8"):
        summary = apply_fp8_quantization(
            model,
            {"fp8": {"enable": True, "recipe": "rowwise"}},
            logger=logger,
        )
    assert calls["actor_config"].recipe == "rowwise"
    assert calls["vendor_config_seen"] is calls["vendor_config"]
    assert calls["converted_paths"] == [
        "layers.0.self_attn.q_proj",
        "layers.0.self_attn.o_proj",
        "layers.0.mlp.shared_expert.gate_proj",
    ]
    assert summary.selected_modules == 3
    assert summary.converted_types == {"_FakeQuantLinear": 3}
    assert summary.skipped == {"ignored": 7, "unaligned_16": 1}
    assert summary.parameter_names_unchanged
    assert summary.parameter_shapes_dtypes_unchanged
    assert summary.state_dict_keys_unchanged
    assert summary.weight_objects_preserved
    assert "selected=3" in caplog.text
    assert "weight_objects_preserved=True" in caplog.text
    assert [name for name, _ in model.named_parameters()] == names_before
    modules = dict(model.named_modules())
    for path in calls["converted_paths"]:
        assert type(modules[path]) is _FakeQuantLinear
        assert modules[path].weight is original_weights[path]
    assert type(modules["layers.0.self_attn.k_proj"]) is nn.Linear
    assert type(modules["layers.0.mlp.experts.0"]) is nn.Linear
    assert list(model.state_dict()) == list(state_before)

    restored = _build_tiny_actor()
    restored.load_state_dict(copy.deepcopy(state_before), strict=True)
    for name, tensor in restored.state_dict().items():
        assert torch.equal(tensor, state_before[name])


@pytest.mark.parametrize(
    ("mode", "message"),
    [
        ("noop", "remain native nn.Linear"),
        ("replace_weight", "replaced the master weight Parameter object"),
        ("drop_bias", "parameter names missing=.*bias"),
        ("extra_parameter", "unexpected=.*extra"),
    ],
)
def test_apply_fp8_postconditions_reject_broken_conversion(monkeypatch, mode, message):
    _install_fake_backend(monkeypatch, mode=mode)
    model = _build_tiny_actor()
    with pytest.raises(RuntimeError, match=message):
        apply_fp8_quantization(model, {"fp8": {"enable": True}})


def test_apply_fp8_rejects_empty_selection(monkeypatch):
    calls = _install_fake_backend(monkeypatch)
    model = _build_tiny_actor()
    with pytest.raises(
        ValueError, match="no dense nn.Linear or grouped MoE block matched"
    ):
        apply_fp8_quantization(
            model,
            {"fp8": {"enable": True, "dense": {"min_in_features": 4096}}},
        )
    assert "converted_paths" not in calls


def test_torchao_ascend_rowwise_config_selects_npu_fast_path():
    pytest.importorskip("torchao")
    pytest.importorskip("torchao_ascend")
    quantize_, rowwise = quantization._load_torchao_ascend_fp8_backend(
        parse_fp8_config({"enable": True, "recipe": "rowwise"})
    )
    assert callable(quantize_)
    assert rowwise.recipe == "rowwise"
    assert rowwise.round_scales_to_power_of_2 is False
    assert rowwise.alignment == 16
    _, blockwise = quantization._load_torchao_ascend_fp8_backend(
        parse_fp8_config({"enable": True, "recipe": "blockwise"})
    )
    assert blockwise.recipe == "blockwise"
    assert blockwise.alignment == 128


def test_torchao_ascend_hifloat8_and_mxfp8_configs():
    pytest.importorskip("torchao")
    pytest.importorskip("torchao_ascend")
    quantize_, hi_config = quantization._load_torchao_ascend_fp8_backend(
        parse_fp8_config({"enable": True, "recipe": "hifloat8"})
    )
    assert callable(quantize_)
    assert type(hi_config).__name__ == "HiFloat8Config"
    hi_linear = hi_config.linear_config
    assert hi_linear.input_dst_type_max == 15.0
    assert hi_linear.weight_dst_type_max == 15.0
    assert hi_linear.grad_dst_type_max == 224.0
    _, mx_config = quantization._load_torchao_ascend_fp8_backend(
        parse_fp8_config({"enable": True, "recipe": "mxfp8"})
    )
    assert type(mx_config).__name__ == "MXFP8LinearConfig"
    assert mx_config.quant_mode == "jit_quant"
    assert mx_config.quant_format == "E4M3"


def _assert_checkpoint_roundtrip(converted_model, plain_state):
    result = converted_model.load_state_dict(copy.deepcopy(plain_state), strict=True)
    assert not result.missing_keys
    assert not result.unexpected_keys
    fresh = _build_tiny_actor()
    fresh.load_state_dict(copy.deepcopy(converted_model.state_dict()), strict=True)
    for name, tensor in fresh.state_dict().items():
        assert torch.equal(tensor, plain_state[name])


def test_apply_real_torchao_rowwise_conversion_on_cpu():
    pytest.importorskip("torchao")
    try:
        import torchao_ascend  # noqa: F401
    except Exception as error:
        pytest.skip(f"torchao_ascend unavailable on CPU: {error}")
    model = _build_tiny_actor()
    names_before = [name for name, _ in model.named_parameters()]
    state_keys_before = list(model.state_dict())
    plain_state = {
        name: tensor.detach().clone() for name, tensor in model.state_dict().items()
    }
    original_weights = {
        name: module.weight
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear)
    }
    summary = apply_fp8_quantization(
        model, {"fp8": {"enable": True, "recipe": "rowwise"}}
    )
    assert summary.selected_modules == 3
    assert summary.converted_types == {"Float8Linear": 3}
    assert summary.parameter_names_unchanged
    assert summary.state_dict_keys_unchanged
    assert summary.weight_objects_preserved
    assert [name for name, _ in model.named_parameters()] == names_before
    assert list(model.state_dict()) == state_keys_before
    modules = dict(model.named_modules())
    for name in (
        "layers.0.self_attn.q_proj",
        "layers.0.self_attn.o_proj",
        "layers.0.mlp.shared_expert.gate_proj",
    ):
        assert type(modules[name]).__name__ == "Float8Linear"
        assert modules[name].weight is original_weights[name]
    _assert_checkpoint_roundtrip(model, plain_state)


def test_apply_real_torchao_hifloat8_conversion_on_cpu():
    pytest.importorskip("torchao")
    try:
        import torchao_ascend  # noqa: F401
    except Exception as error:
        pytest.skip(f"torchao_ascend unavailable on CPU: {error}")
    model = _build_tiny_actor()
    names_before = [name for name, _ in model.named_parameters()]
    state_keys_before = list(model.state_dict())
    plain_state = {
        name: tensor.detach().clone() for name, tensor in model.state_dict().items()
    }
    original_weights = {
        name: module.weight
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear)
    }
    summary = apply_fp8_quantization(
        model, {"fp8": {"enable": True, "recipe": "hifloat8"}}
    )
    assert summary.selected_modules == 3
    assert summary.converted_types == {"HiFloat8Linear": 3}
    assert summary.parameter_names_unchanged
    assert summary.state_dict_keys_unchanged
    assert summary.weight_objects_preserved
    assert [name for name, _ in model.named_parameters()] == names_before
    assert list(model.state_dict()) == state_keys_before
    modules = dict(model.named_modules())
    for name in (
        "layers.0.self_attn.q_proj",
        "layers.0.self_attn.o_proj",
        "layers.0.mlp.shared_expert.gate_proj",
    ):
        assert type(modules[name]).__name__ == "HiFloat8Linear"
        assert modules[name].weight is original_weights[name]
    _assert_checkpoint_roundtrip(model, plain_state)


def test_apply_real_torchao_mxfp8_jit_quant_patch_on_cpu():
    pytest.importorskip("torchao")
    try:
        import torchao_ascend  # noqa: F401
    except Exception as error:
        pytest.skip(f"torchao_ascend unavailable on CPU: {error}")
    model = _build_tiny_actor()
    names_before = [name for name, _ in model.named_parameters()]
    state_keys_before = list(model.state_dict())
    plain_state = {
        name: tensor.detach().clone() for name, tensor in model.state_dict().items()
    }
    original_weights = {
        name: module.weight
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear)
    }
    summary = apply_fp8_quantization(
        model, {"fp8": {"enable": True, "recipe": "mxfp8"}}
    )
    assert summary.selected_modules == 3
    assert summary.converted_types == {"Linear+MXFP8LinearConfig": 3}
    assert summary.parameter_names_unchanged
    assert summary.state_dict_keys_unchanged
    assert summary.weight_objects_preserved
    assert [name for name, _ in model.named_parameters()] == names_before
    assert list(model.state_dict()) == state_keys_before
    modules = dict(model.named_modules())
    for name in (
        "layers.0.self_attn.q_proj",
        "layers.0.self_attn.o_proj",
        "layers.0.mlp.shared_expert.gate_proj",
    ):
        assert type(modules[name]) is nn.Linear
        assert modules[name]._quant_config.quant_mode == "jit_quant"
        assert modules[name].weight is original_weights[name]
    _assert_checkpoint_roundtrip(model, plain_state)


class _TinyExpert(nn.Module):
    def __init__(self, hidden: int, intermediate: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, intermediate, bias=False)
        self.up_proj = nn.Linear(hidden, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False)

    def act_fn(self, value: torch.Tensor) -> torch.Tensor:
        return F.silu(value)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(value)) * self.up_proj(value))


class _TinyShared(nn.Module):
    def __init__(self, hidden: int, intermediate: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, intermediate, bias=False)
        self.up_proj = nn.Linear(hidden, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(value)) * self.up_proj(value))


class _FakeMoEBlock(nn.Module):
    def __init__(self, num_experts: int, hidden: int, intermediate: int):
        super().__init__()
        self.num_experts = num_experts
        self.experts = nn.ModuleList(
            [_TinyExpert(hidden, intermediate) for _ in range(num_experts)]
        )
        self.shared_expert = _TinyShared(hidden, intermediate)
        self._use_shared_expert_gate = False

    def _compute_experts(self, hidden, routing_weights, selected_experts):
        raise AssertionError("eager compute must not run")


def _fake_grouped_linear(
    inputs: torch.Tensor, weight_out_first: torch.Tensor, offsets: torch.Tensor
) -> torch.Tensor:
    parts = []
    start = 0
    for expert, end in enumerate(offsets.tolist()):
        end = int(end)
        if end > start:
            parts.append(inputs[start:end] @ weight_out_first[expert].t())
        start = end
    if not parts:
        return inputs.new_zeros((0, weight_out_first.shape[1]))
    return torch.cat(parts, dim=0)


def _eager_moe_forward(block, hidden, routing_weights, selected_experts):
    expert_outputs = torch.stack([expert(hidden) for expert in block.experts], dim=0)
    mask = F.one_hot(selected_experts, num_classes=block.num_experts).float()
    weights = (mask * routing_weights.unsqueeze(-1).float()).sum(dim=1).to(hidden.dtype)
    routed = torch.einsum("ebd,be->bd", expert_outputs, weights)
    return routed + block.shared_expert(hidden)


def _tiny_moe_inputs(num_experts: int, top_k: int, tokens: int, hidden: int):
    scores = torch.randn(tokens, num_experts)
    selected = torch.topk(scores, top_k, dim=-1).indices
    routing = torch.softmax(scores.gather(1, selected), dim=-1) * 4.0
    hidden_states = torch.randn(tokens, hidden)
    return hidden_states, routing.detach().requires_grad_(True), selected


def test_grouped_moe_matches_eager_forward_and_gradients():
    torch.manual_seed(17)
    block = _FakeMoEBlock(num_experts=4, hidden=8, intermediate=6)
    eager = copy.deepcopy(block)
    hidden, routing, selected = _tiny_moe_inputs(4, 2, 6, 8)
    eager_hidden = hidden.clone().requires_grad_(True)
    eager_routing = routing.detach().clone().requires_grad_(True)
    expected = _eager_moe_forward(eager, eager_hidden, eager_routing, selected)
    out = compute_grouped_moe(
        block,
        hidden,
        routing,
        selected,
        grouped_linear=_fake_grouped_linear,
    )
    assert torch.allclose(out, expected, atol=1e-5, rtol=1e-5)

    target = torch.randn_like(out)
    (out * target).sum().backward()
    (expected * target).sum().backward()
    grouped_grads = dict(block.named_parameters())
    for name, param in eager.named_parameters():
        assert param.grad is not None
        assert grouped_grads[name].grad is not None
        torch.testing.assert_close(
            grouped_grads[name].grad, param.grad, atol=1e-5, rtol=1e-4
        )
    assert routing.grad is not None and routing.grad.abs().sum() > 0


def test_install_grouped_moe_keeps_state_dict_and_weights():
    torch.manual_seed(23)
    block = _FakeMoEBlock(num_experts=4, hidden=8, intermediate=6)
    state_before = list(block.state_dict())
    weight_ids = {name: id(param) for name, param in block.named_parameters()}
    LingbotFP8Model().configure_fp8({}, [block], _fake_grouped_linear)
    assert "_compute_experts" in vars(block)
    assert list(block.state_dict()) == state_before
    assert {name: id(param) for name, param in block.named_parameters()} == weight_ids

    hidden, routing, selected = _tiny_moe_inputs(4, 2, 6, 8)
    out = block._compute_experts(hidden, routing, selected)
    assert torch.isfinite(out).all()
    out.square().sum().backward()
    assert block.experts[0].gate_proj.weight.grad is not None


def test_select_fp8_linears_excludes_grouped_moe_experts():
    block = _FakeMoEBlock(num_experts=4, hidden=16, intermediate=32)
    model = nn.Module()
    model.layers = nn.ModuleList([block])
    config = parse_fp8_config(
        {"enable": True, "recipe": "rowwise", "moe": {"enable": True}}
    )
    selection = select_fp8_linears(model, config, grouped_experts=[block.experts])
    assert all(".experts." not in path for path in selection.selected)
    assert selection.skipped["grouped_moe_experts"] == 12
    assert "layers.0.shared_expert.gate_proj" in selection.selected


def test_apply_fp8_moe_only_is_in_place_and_needs_no_dense_backend(monkeypatch):
    torch.manual_seed(29)
    block = _FakeMoEBlock(num_experts=4, hidden=16, intermediate=32)
    model = LingbotFP8Model()
    model.layers = nn.ModuleList([block])
    state_keys = list(model.state_dict())
    param_ids = {name: id(param) for name, param in model.named_parameters()}
    monkeypatch.setattr(model, "fp8_moe_blocks", lambda: {block: block.experts})
    monkeypatch.setattr(quantization, "_grouped_fp8_linear", _fake_grouped_linear)

    def fail_dense_loader(_config):
        raise AssertionError("dense backend must not load when dense is disabled")

    monkeypatch.setattr(
        quantization, "_load_torchao_ascend_fp8_backend", fail_dense_loader
    )
    summary = apply_fp8_quantization(
        model,
        {
            "fp8": {
                "enable": True,
                "recipe": "rowwise",
                "dense": {"enable": False},
                "moe": {"enable": True},
            }
        },
    )
    assert summary is not None
    assert summary.moe_recipe == "rowwise"
    assert summary.moe_blocks_converted == 1
    assert summary.selected_modules == 0
    assert list(model.state_dict()) == state_keys
    assert {name: id(param) for name, param in model.named_parameters()} == param_ids
    hidden, routing, selected = _tiny_moe_inputs(4, 2, 6, 16)
    out = block._compute_experts(hidden, routing, selected)
    assert torch.isfinite(out).all()


def test_apply_fp8_moe_rejects_unsupported_layout(monkeypatch):
    model = LingbotFP8Model()
    model.num_experts = 2
    model.experts = nn.ModuleList()
    monkeypatch.setattr(model, "fp8_moe_blocks", lambda: {model: model.experts})
    with pytest.raises(ValueError, match="eager experts"):
        apply_fp8_quantization(
            model,
            {
                "fp8": {
                    "enable": True,
                    "dense": {"enable": False},
                    "moe": {"enable": True},
                }
            },
        )


def test_residual_output_clone_hooks_for_lingbot_linear_names():
    model = LingbotFP8Model()
    model.self_attn = nn.Module()
    model.self_attn.o_proj = nn.Linear(4, 4, bias=False)
    model.mlp = nn.Module()
    model.mlp.down_proj = nn.Linear(4, 4, bias=False)
    model.mlp.other = nn.Linear(4, 4, bias=False)
    modules = dict(model.named_modules())
    selected = [
        "self_attn.o_proj",
        "mlp.down_proj",
        "mlp.other",
    ]
    model.configure_fp8(
        {key: modules[key] for key in selected}, [], _fake_grouped_linear
    )
    assert len(modules["self_attn.o_proj"]._forward_hooks) == 1
    assert len(modules["mlp.down_proj"]._forward_hooks) == 1
    assert len(modules["mlp.other"]._forward_hooks) == 0
    value = torch.randn(2, 4, requires_grad=True)
    residual = torch.randn(2, 4)
    out = modules["self_attn.o_proj"](value)
    out += residual
    out.sum().backward()
    assert value.grad is not None and torch.isfinite(value.grad).all()


def test_fp8_policy_owns_residual_hooks(monkeypatch):
    _install_fake_backend(monkeypatch)
    for model_type in (nn.Module, LingbotFP8Model):
        model = model_type()
        model.self_attn = nn.Module()
        model.self_attn.o_proj = nn.Linear(16, 16)
        apply_fp8_quantization(model, {"fp8": {"enable": True}})
        assert len(model.self_attn.o_proj._forward_hooks) == int(
            model_type is LingbotFP8Model
        )


def test_grouped_fp8_requires_a_policy_with_routed_experts():
    model = nn.Sequential(nn.Linear(16, 16))
    with pytest.raises(ValueError, match="no eligible blocks"):
        apply_fp8_quantization(
            model, {"fp8": {"enable": True, "moe": {"enable": True}}}
        )
    assert type(model[0]) is nn.Linear
