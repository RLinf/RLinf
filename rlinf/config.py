# Copyright 2025 The RLinf Authors.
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

import dataclasses
import importlib.util
import logging
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from enum import Enum
from typing import TYPE_CHECKING, Any, Callable, ClassVar, Optional

import torch
import torch.nn.functional as F
from omegaconf import ListConfig, OmegaConf, open_dict
from omegaconf.dictconfig import DictConfig

# Register built-in physical robots before parsing cluster hardware configs.
import rlinf.robotics.robots  # noqa: F401
from rlinf.envs.layout import EnvLayout, EnvSpec
from rlinf.scheduler.cluster import Cluster, load_user_extension_module
from rlinf.scheduler.placement import ComponentPlacement
from rlinf.utils.fsdp_config import validate_fsdp_wrapper_config
from rlinf.utils.placement import (
    EmbodiedComponentPlacement,
    HybridComponentPlacement,
    ModelParallelComponentPlacement,
    PlacementMode,
)
from rlinf.utils.precision import (
    normalize_fp32_modules,
)
from rlinf.utils.precision import (
    torch_dtype_from_precision as torch_dtype_from_precision,
)

if TYPE_CHECKING:
    from megatron.core.model_parallel_config import ModelParallelConfig
    from megatron.core.transformer.transformer_config import TransformerConfig

logging.getLogger().setLevel(logging.INFO)


class ObsContract(Enum):
    """Observation shape a policy consumes at its training entry point."""

    STATE = "state"
    PREFIX = "prefix"


@dataclasses.dataclass(frozen=True)
class SupportedModel:
    value: str

    models: ClassVar[dict[str, "SupportedModel"]] = {}

    @classmethod
    def register(cls, value: str, force: bool = False) -> "SupportedModel":
        if not value:
            raise ValueError("model_type must be a non-empty string.")
        if value in cls.models:
            if not force:
                raise ValueError(
                    f"Model type `{value}` is already registered. "
                    "Set force=True to override it."
                )
        else:
            cls.models[value] = cls.__private_create__(value)
        return cls.models[value]

    @classmethod
    def get(cls, value: str) -> "SupportedModel":
        if value not in cls.models:
            supported_models = sorted(cls.models)
            raise NotImplementedError(
                f"Model Type: {value} not supported. Supported models: {supported_models}"
            )
        return cls.models[value]

    def __new__(cls, value: str):
        return cls.get(value)

    @classmethod
    def __private_create__(cls, value: str) -> "SupportedModel":
        obj = object.__new__(cls)
        object.__setattr__(obj, "value", value)
        return obj


SupportedModel.QWEN2_5 = SupportedModel.register("qwen2.5", force=True)
SupportedModel.QWEN2_5_VL = SupportedModel.register("qwen2.5_vl", force=True)
SupportedModel.QWEN3 = SupportedModel.register("qwen3", force=True)
SupportedModel.QWEN3_5 = SupportedModel.register("qwen3_5", force=True)
SupportedModel.QWEN3_VL = SupportedModel.register("qwen3_vl", force=True)
SupportedModel.QWEN3_MOE = SupportedModel.register("qwen3_moe", force=True)
SupportedModel.OPENVLA = SupportedModel.register("openvla", force=True)
SupportedModel.OPENVLA_OFT = SupportedModel.register("openvla_oft", force=True)
SupportedModel.MOLMOACT2 = SupportedModel.register("molmoact2", force=True)
SupportedModel.OPENPI = SupportedModel.register("openpi", force=True)
SupportedModel.PSI0 = SupportedModel.register("psi0", force=True)
SupportedModel.PI0_FAST = SupportedModel.register("pi0_fast", force=True)
SupportedModel.STARVLA = SupportedModel.register("starvla", force=True)
SupportedModel.MLP_POLICY = SupportedModel.register("mlp_policy", force=True)
SupportedModel.RLT_MLP_POLICY = SupportedModel.register("rlt_mlp_policy", force=True)
SupportedModel.RLT_TD3_MLP_POLICY = SupportedModel.register(
    "rlt_td3_mlp_policy", force=True
)
SupportedModel.PREFIX_POLICY = SupportedModel.register("prefix_policy", force=True)
SupportedModel.GR00T = SupportedModel.register("gr00t", force=True)
SupportedModel.DEXBOTIC_PI = SupportedModel.register("dexbotic_pi", force=True)
SupportedModel.DEXBOTIC_DM0 = SupportedModel.register("dexbotic_dm0", force=True)
SupportedModel.DREAMZERO = SupportedModel.register("dreamzero", force=True)
SupportedModel.FASTWAM = SupportedModel.register("fastwam", force=True)
SupportedModel.COSMOS3 = SupportedModel.register("cosmos3", force=True)
SupportedModel.OPENWAM = SupportedModel.register("openwam", force=True)
SupportedModel.CNN_POLICY = SupportedModel.register("cnn_policy", force=True)
SupportedModel.FLOW_POLICY = SupportedModel.register("flow_policy", force=True)
SupportedModel.CMA_POLICY = SupportedModel.register("cma", force=True)
SupportedModel.LINGBOTVLA = SupportedModel.register("lingbotvla", force=True)
SupportedModel.LINGBOTVLAV2 = SupportedModel.register("lingbotvlav2", force=True)
SupportedModel.ABOT_M0 = SupportedModel.register("abot_m0", force=True)
SupportedModel.RESNET_REWARD = SupportedModel.register("resnet", force=True)
SupportedModel.RECAP_VALUE_MODEL = SupportedModel.register(
    "recap_value_model", force=True
)
SupportedModel.STEAM_VALUE_MODEL = SupportedModel.register(
    "steam_value_model", force=True
)
SupportedModel.SD3 = SupportedModel.register("sd3", force=True)
SupportedModel.WAN22_TI2V_5B = SupportedModel.register("wan22_ti2v_5b", force=True)

SupportedModel.QWEN2_5_VL_SFT = SupportedModel.register("qwen2.5_vl", force=True)
SupportedModel.QWEN3_VL_SFT = SupportedModel.register("qwen3_vl", force=True)
SupportedModel.QWEN3_VL_MOE_SFT = SupportedModel.register("qwen3_vl_moe", force=True)
SupportedModel.GR00T_N1D6 = SupportedModel.register("gr00t_n1d6", force=True)
SupportedModel.DEEPSEEK_V3 = SupportedModel.register("deepseek_v3", force=True)
# GLM-4.7-Flash: MLA (DeepSeek-V3-style) + GLM MoE + MTP, via Megatron-Bridge
# GLM47FlashBridge (megatron-bridge >=0.5.0). Needs mcore 0.18.
SupportedModel.GLM4_MOE_LITE = SupportedModel.register("glm4_moe_lite", force=True)
SupportedModel.GR00T_N1D7 = SupportedModel.register("gr00t_n1d7", force=True)
SupportedModel.EVO1 = SupportedModel.register("evo1", force=True)
SupportedModel.SUPERMIMIC = SupportedModel.register("supermimic", force=True)

# Policies whose training entry point reads a contract other than ``obs["states"]``.
# ``register_model`` fills this for out-of-tree models through ``obs_contract``.
MODEL_OBS_CONTRACT: dict[SupportedModel, ObsContract] = {
    SupportedModel.PREFIX_POLICY: ObsContract.PREFIX,
}


def get_model_obs_contract(model_type: SupportedModel) -> ObsContract:
    """Return the observation contract a registered model declares."""
    return MODEL_OBS_CONTRACT.get(model_type, ObsContract.STATE)


DIFFUSION_MODELS = {SupportedModel.SD3, SupportedModel.WAN22_TI2V_5B}

EMBODIED_MODEL = set(
    {
        SupportedModel.OPENVLA,
        SupportedModel.OPENVLA_OFT,
        SupportedModel.OPENPI,
        SupportedModel.PSI0,
        SupportedModel.PI0_FAST,
        SupportedModel.STARVLA,
        SupportedModel.MLP_POLICY,
        SupportedModel.RLT_MLP_POLICY,
        SupportedModel.RLT_TD3_MLP_POLICY,
        SupportedModel.PREFIX_POLICY,
        SupportedModel.GR00T,
        SupportedModel.DEXBOTIC_PI,
        SupportedModel.DEXBOTIC_DM0,
        SupportedModel.DREAMZERO,
        SupportedModel.FASTWAM,
        SupportedModel.COSMOS3,
        SupportedModel.OPENWAM,
        SupportedModel.CNN_POLICY,
        SupportedModel.FLOW_POLICY,
        SupportedModel.CMA_POLICY,
        SupportedModel.LINGBOTVLA,
        SupportedModel.LINGBOTVLAV2,
        SupportedModel.ABOT_M0,
        SupportedModel.RESNET_REWARD,
        SupportedModel.GR00T_N1D6,
        SupportedModel.GR00T_N1D7,
        SupportedModel.RECAP_VALUE_MODEL,
        SupportedModel.STEAM_VALUE_MODEL,
        SupportedModel.EVO1,
        SupportedModel.SUPERMIMIC,
    }
)

# The models whose predict_action_batch reads each of EnvSpec.POLICY_FIELDS.
POLICY_FIELD_MODELS: dict[str, frozenset] = {
    "unnorm_key": frozenset({SupportedModel.OPENVLA_OFT}),
}


SUPPORTED_ROLLOUT_BACKENDS = ["sglang", "vllm"]
SUPPORTED_TASK_TYPE = [
    "embodied",
    "embodied_eval",
    "reasoning",
    "reasoning_eval",
    "coding_online_rl",
    "sft",
    "offline",
]
SUPPORTED_TRAINING_BACKENDS = ["megatron", "fsdp"]

__all__ = ["build_config"]


@torch.jit.script
def gelu_impl(x):
    """
    OpenAI's gelu implementation.
    """
    return (
        0.5 * x * (1.0 + torch.tanh(0.7978845608028654 * x * (1.0 + 0.044715 * x * x)))
    )


def openai_gelu(x):
    return gelu_impl(x)


try:
    jit_fuser = torch.compile
except Exception:
    jit_fuser = torch.jit.script


@jit_fuser
def squared_relu(x):
    return torch.pow(torch.nn.functional.relu(x), 2)


# This is actually Python equivalent of torch.nn.functional.gelu(), also with type hints for ONNX exporter
@torch.jit.script
def erf_gelu(x):
    return (
        x
        * 0.5
        * (
            torch.erf(x / 1.41421).to(dtype=x.dtype)
            + torch.ones_like(x).to(dtype=x.dtype)
        )
    )


def activation_to_func(
    activation: str, openai_gelu: bool = False, onnx_safe: bool = False
) -> Callable:
    """
    Converts an activation function represented as a string to a function.

    Args:
        activation (str): string representation of an activation function, typically gotten from the model config.
        openai_gelu (bool): whether to use the OpenAI GELU implementation. Used with HF compatibility.
        onnx_safe (bool): whether to use the ONNX-compatible implementation of GELU.

    Returns:
        Callable: the activation function.
    """

    supported_activations = [
        "gelu",
        "geglu",
        "reglu",
        "swiglu",
        "squared-relu",
        "fast-geglu",
        "fast-swiglu",
        "fast-reglu",
        "approx-gelu",
    ]

    if activation not in supported_activations:
        raise ValueError(
            f"Unsupported activation {activation}. Supported activations: {supported_activations} "
        )

    # Give openai_gelu precedence over other activations if set, for HF compatibility.
    # Normally this is off and shouldn't affect regular model training.
    if openai_gelu:
        activation_func = openai_gelu
    elif activation in ["gelu", "geglu", "fast-geglu"]:
        activation_func = F.gelu
    elif onnx_safe:
        activation_func = erf_gelu
    elif activation in ["reglu", "fast-reglu"]:
        activation_func = F.relu
    elif activation in ["swiglu", "fast-swiglu"]:
        # SiLU or sigmoid linear unit is the same as swish with beta = 1 (which is what https://arxiv.org/pdf/2002.05202.pdf uses.)
        activation_func = F.silu
    elif activation == "squared-relu":
        activation_func = squared_relu

    return activation_func


def _inherit_rollout_model_path(
    rollout_cfg: Optional[DictConfig], actor_cfg: Optional[DictConfig]
) -> None:
    """Default ``rollout.model.model_path`` to ``actor.model.model_path`` when unset."""
    if rollout_cfg is None or actor_cfg is None:
        return
    actor_model_path = OmegaConf.select(actor_cfg, "model.model_path", default=None)
    if actor_model_path is None:
        return
    with open_dict(rollout_cfg):
        rollout_model = rollout_cfg.get("model", None)
        if rollout_model is None:
            rollout_cfg.model = OmegaConf.create({"model_path": actor_model_path})
            return
        with open_dict(rollout_model):
            if rollout_model.get("model_path", None) is None:
                rollout_model.model_path = actor_model_path


def _validate_megatron_mtp_cfg(cfg: DictConfig) -> None:
    if cfg.model.get("model_type") != SupportedModel.QWEN3_5.value:
        return
    with open_dict(cfg.model):
        cfg.model.setdefault("load_mtp", False)
        cfg.model.setdefault("mtp_loss_scaling_factor", 0.1)
    load_mtp = cfg.model.load_mtp
    assert isinstance(load_mtp, bool), (
        f"actor.model.load_mtp must be a boolean, got {load_mtp!r}."
    )
    scale = cfg.model.mtp_loss_scaling_factor
    assert (
        isinstance(scale, (int, float))
        and not isinstance(scale, bool)
        and math.isfinite(scale)
    ), f"mtp_loss_scaling_factor must be a finite number, got {scale!r}."


def _validate_sync_fp32_modules_cfg(
    rollout_cfg: DictConfig | None,
    actor_cfg: DictConfig | None = None,
) -> None:
    if rollout_cfg is None:
        return
    sync_fp32_modules = normalize_fp32_modules(
        rollout_cfg.get("sync_fp32_modules", None),
        field_name="rollout.sync_fp32_modules",
    )
    if not sync_fp32_modules:
        return
    rollout_backend = rollout_cfg.get("rollout_backend", "sglang")
    if rollout_backend != "sglang":
        raise ValueError(
            "rollout.sync_fp32_modules is only supported with "
            f"rollout.rollout_backend='sglang', got {rollout_backend!r}."
        )
    if actor_cfg is not None and actor_cfg.get("training_backend", None) not in (
        None,
        "fsdp",
    ):
        raise ValueError(
            "rollout.sync_fp32_modules is only supported with "
            "actor.training_backend='fsdp', got "
            f"{actor_cfg.get('training_backend')!r}."
        )


def _validate_grpo_std_floor(algorithm_cfg: DictConfig | None) -> None:
    if algorithm_cfg is None:
        return
    raw = algorithm_cfg.get("grpo_std_floor", None)
    if raw is None:
        return
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(
            "algorithm.grpo_std_floor must be a non-negative number or None, "
            f"got {raw!r}."
        )
    val = float(raw)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(
            f"algorithm.grpo_std_floor must be finite and >= 0, got {raw!r}."
        )


def validate_rollout_cfg(cfg, algorithm_cfg, actor_cfg=None):
    """Normalize rollout options using the actor's already validated model options."""
    SupportedModel(cfg.model.model_type)  # To validate model_type is supported

    def validate_sglang_cfg(cfg):
        assert cfg is not None, (
            "sglang config must be specified if rollout_backend is sglang."
        )
        cfg.attention_backend = cfg.get("attention_backend", "triton")
        cfg.decode_log_interval = cfg.get("decode_log_interval", 500000)
        cfg.use_torch_compile = cfg.get("use_torch_compile", False)
        cfg.torch_compile_max_bs = cfg.get("torch_compile_max_bs", 128)

        serving_mode = cfg.get("serving_mode", None)
        backend_type = cfg.get("backend_type", "engine")
        assert backend_type in ("engine", "server"), (
            f"rollout.sglang.backend_type must be 'engine' or 'server', "
            f"but got {backend_type!r}."
        )
        assert serving_mode in (None, "worker_http"), (
            f"rollout.sglang.serving_mode must be None or 'worker_http' for "
            f"LLM rollout, but got {serving_mode!r}."
        )
        # For LLM rollout, only SGLangWorker (serving_mode unset) supports
        # backend_type='server'; serving_mode='worker_http' runs in-process.
        assert not (serving_mode is not None and backend_type == "server"), (
            f"rollout.sglang.serving_mode={serving_mode!r} does not support "
            f"backend_type=server; the server backend is only implemented for "
            f"the default serving worker (leave serving_mode unset)."
        )
        return cfg

    def validate_vllm_cfg(cfg):
        assert cfg is not None, (
            "vllm config must be specified if rollout_backend is vllm."
        )
        cfg.attention_backend = cfg.get("attention_backend", "FLASH_ATTN")
        cfg.enable_chunked_prefill = cfg.get("enable_chunked_prefill", True)
        cfg.enable_prefix_caching = cfg.get("enable_prefix_caching", True)
        cfg.enable_flash_infer_sampler = cfg.get("enable_flash_infer_sampler", True)
        cfg.max_num_batched_tokens = cfg.get("max_num_batched_tokens", None)
        cfg.torch_profiler_dir = cfg.get("torch_profiler_dir", None)
        return cfg

    with open_dict(cfg):
        _inherit_rollout_model_path(cfg, actor_cfg)
        cfg.gpu_memory_utilization = cfg.get("gpu_memory_utilization", 0.65)
        assert cfg.model.get("model_path") is not None, (
            "rollout.model.model_path must be specified for rollout."
        )

        cfg.model.trust_remote_code = cfg.model.get(
            "trust_remote_code",
            OmegaConf.select(
                actor_cfg if actor_cfg is not None else OmegaConf.create({}),
                "tokenizer.trust_remote_code",
                default=False,
            ),
        )

        cfg.disable_log_stats = cfg.get("disable_log_stats", False)
        cfg.detokenize = cfg.get("detokenize", False)
        cfg.rollout_backend = cfg.get("rollout_backend", "sglang")
        assert cfg.rollout_backend in SUPPORTED_ROLLOUT_BACKENDS, (
            f"rollout_backend must be one of {SUPPORTED_ROLLOUT_BACKENDS}."
        )
        _validate_sync_fp32_modules_cfg(cfg, actor_cfg)
        cfg.sync_mtp = False
        qwen_megatron = (
            actor_cfg is not None
            and actor_cfg.get("training_backend") == "megatron"
            and (
                cfg.model.model_type == "qwen3_5"
                or actor_cfg.model.get("model_type") == "qwen3_5"
            )
        )
        if qwen_megatron:
            assert actor_cfg.model.get("model_type") == cfg.model.model_type, (
                f"Megatron actor.model.model_type must match rollout model_type "
                f"{cfg.model.model_type!r}, got {actor_cfg.model.get('model_type')!r}."
            )
            load_mtp = actor_cfg.model.load_mtp
        cfg.return_logprobs = cfg.return_logprobs or algorithm_cfg.get(
            "importance_sampling_fix", False
        )
        if cfg.rollout_backend == "sglang":
            cfg.sglang = validate_sglang_cfg(cfg.sglang)
            if qwen_megatron:
                cfg.sync_mtp = load_mtp
                algorithm = cfg.sglang.get("speculative_algorithm")
                draft_path = cfg.sglang.get("speculative_draft_model_path")
                assert draft_path in (None, cfg.model.model_path), (
                    "Qwen3.5 does not support an external draft checkpoint; "
                    f"expected {cfg.model.model_path!r}, got {draft_path!r}."
                )
                if not load_mtp:
                    assert algorithm is None and draft_path is None, (
                        "Qwen3.5 speculative decoding requires load_mtp=True; "
                        f"got algorithm={algorithm!r}, draft={draft_path!r}."
                    )
                if load_mtp:
                    assert algorithm is None or algorithm.upper() in (
                        "NEXTN",
                        "EAGLE",
                    ), (
                        "actor.model.load_mtp=True requires NEXTN or its EAGLE "
                        f"alias, got speculative_algorithm={algorithm!r}."
                    )
                    mamba_strategy = cfg.sglang.get(
                        "mamba_scheduler_strategy"
                    ) or cfg.sglang.get("mamba_radix_cache_strategy")
                    if mamba_strategy is None:
                        mamba_strategy = "no_buffer"
                    defaults = {
                        "speculative_algorithm": "NEXTN",
                        "speculative_draft_model_path": cfg.model.model_path,
                        "speculative_num_steps": 1,
                        "speculative_num_draft_tokens": 2,
                        "speculative_eagle_topk": 1,
                        "disable_radix_cache": mamba_strategy == "no_buffer",
                    }
                    for name, value in defaults.items():
                        if cfg.sglang.get(name) is None:
                            cfg.sglang[name] = value
            from rlinf.workers.rollout.sglang.server_args import (
                validate_sglang_config,
            )

            validate_sglang_config(
                cfg.sglang,
                sync_mtp=cfg.sync_mtp,
                is_rl_training=actor_cfg is not None,
            )

        else:
            if qwen_megatron and load_mtp:
                raise ValueError(
                    "Qwen3.5 MTP weight synchronization requires "
                    "rollout_backend='sglang'; got rollout_backend='vllm' "
                    "with actor.model.load_mtp=True."
                )
            cfg.vllm = validate_vllm_cfg(cfg.vllm)

    return cfg


def hf_rope_parameters(hf_config) -> dict:
    """Read a HuggingFace config's rope settings across transformers 4 and 5.

    transformers 5 replaced the flat ``rope_theta`` / ``rope_scaling`` pair with a
    single ``rope_parameters`` dict, renamed its ``type`` key to ``rope_type``,
    and fills it in even for models that use no scaling (``rope_type: "default"``)
    where transformers 4 left ``rope_scaling`` as ``None``.

    Args:
        hf_config: A ``PretrainedConfig`` (or its ``text_config``).

    Returns:
        The rope settings, always keyed the transformers 5 way.
    """
    params = getattr(hf_config, "rope_parameters", None)
    if isinstance(params, dict):
        return dict(params)

    params = {}
    scaling = getattr(hf_config, "rope_scaling", None)
    if isinstance(scaling, dict):
        params.update(scaling)
        if "type" in params and "rope_type" not in params:
            params["rope_type"] = params["type"]
    theta = getattr(hf_config, "rope_theta", None)
    if theta is not None:
        params["rope_theta"] = theta
    return params


def _resolve_megatron_model_type(model_cfg: DictConfig, hf_config) -> None:
    architectures = hf_config.architectures or []
    model_type = model_cfg.get("model_type")
    if "Qwen3_5ForConditionalGeneration" in architectures:
        if model_type is None:
            with open_dict(model_cfg):
                model_cfg.model_type = SupportedModel.QWEN3_5.value
        else:
            assert model_type == SupportedModel.QWEN3_5.value, (
                f"Qwen3_5ForConditionalGeneration requires model_type='qwen3_5', "
                f"got {model_type!r}."
            )
    elif model_type == SupportedModel.QWEN3_5.value:
        raise ValueError(
            "model_type qwen3_5 requires a Qwen3_5ForConditionalGeneration "
            f"checkpoint, got architectures={architectures}."
        )


def validate_model_cfg_by_hf_config(cfg, hf_model_path, hf_config=None):
    from transformers import AutoConfig

    if hf_config is None:
        hf_config = AutoConfig.from_pretrained(hf_model_path, trust_remote_code=True)
    _resolve_megatron_model_type(cfg.model, hf_config)
    model_type = cfg.model.get("model_type")
    text_config = (
        hf_config.text_config
        if model_type in ("qwen3_vl", "qwen3_vl_moe", "qwen3_5")
        else hf_config
    )

    if (
        "Qwen2ForCausalLM" in hf_config.architectures
        or "Qwen2_5ForCausalLM" in hf_config.architectures
        or "Qwen2_5_VLForConditionalGeneration" in hf_config.architectures
    ):
        qkv_bias = True
    else:
        qkv_bias = getattr(text_config, "attention_bias", False)

    if (
        "Qwen3ForCausalLM" in hf_config.architectures
        or "Qwen3MoeForCausalLM" in hf_config.architectures
        or "Qwen3VLForConditionalGeneration" in hf_config.architectures
        or "Qwen3VLMoeForConditionalGeneration" in hf_config.architectures
        or "Qwen3_5ForConditionalGeneration" in hf_config.architectures
    ):
        qk_layernorm = True
    else:
        qk_layernorm = getattr(cfg.model, "qk_layernorm", False)

    with open_dict(cfg):
        rs = hf_rope_parameters(text_config)
        rtype = rs.get("rope_type", "")
        if rtype in {"linear", "dynamic", "ntk", "yarn"}:
            f = rs.get("factor")
            if f is not None:
                cfg.model.seq_len_interpolation_factor = float(f)
        elif rtype and rtype != "default":
            # mrope. "default" means no scaling at all, which transformers 4
            # reported as rope_scaling=None and so left this untouched.
            cfg.model.seq_len_interpolation_factor = None
        hf_config = text_config

        cfg.model.padded_vocab_size = hf_config.vocab_size
        cfg.model.max_position_embeddings = hf_config.max_position_embeddings
        cfg.model.rotary_base = hf_rope_parameters(hf_config)["rope_theta"]
        cfg.model.share_embeddings_and_output_weights = getattr(
            hf_config, "tie_word_embeddings", False
        )
        cfg.model.num_layers = hf_config.num_hidden_layers
        cfg.model.hidden_size = hf_config.hidden_size
        cfg.model.num_attention_heads = hf_config.num_attention_heads
        cfg.model.num_query_groups = hf_config.num_key_value_heads
        cfg.model.ffn_hidden_size = hf_config.intermediate_size
        cfg.model.attention_dropout = hf_config.attention_dropout
        cfg.model.hidden_dropout = getattr(hf_config, "hidden_dropout", 0.0)
        cfg.model.add_qkv_bias = qkv_bias
        cfg.model.qk_layernorm = qk_layernorm
        cfg.model.layernorm_epsilon = hf_config.rms_norm_eps
        cfg.model.head_dim = getattr(
            hf_config,
            "head_dim",
            cfg.model.hidden_size // cfg.model.num_attention_heads,
        )
        if cfg.model.head_dim is not None:
            cfg.model.kv_channels = cfg.model.head_dim

        # MoE model
        cfg.model.num_moe_experts = getattr(hf_config, "num_experts", None)
        cfg.model.num_experts = getattr(hf_config, "num_experts", None)
        cfg.model.moe_ffn_hidden_size = getattr(
            hf_config, "moe_intermediate_size", None
        )
        cfg.model.moe_router_topk = getattr(hf_config, "num_experts_per_tok", 2)

        # DeepSeek-V3 and glm4_moe_lite text backbone: MLA + MoE with shared expert.
        if model_type in ("deepseek_v3", "glm4_moe_lite"):
            cfg.model.num_moe_experts = getattr(
                hf_config, "n_routed_experts", cfg.model.num_moe_experts
            )
            cfg.model.num_experts = cfg.model.num_moe_experts
            cfg.model.multi_latent_attention = True
            for _mla_field in (
                "q_lora_rank",
                "kv_lora_rank",
                "qk_nope_head_dim",
                "qk_rope_head_dim",
                "v_head_dim",
            ):
                _mla_v = getattr(hf_config, _mla_field, None)
                if _mla_v is not None:
                    cfg.model[_mla_field] = _mla_v
            _moe_inter = getattr(hf_config, "moe_intermediate_size", 0) or 0
            _n_shared = getattr(hf_config, "n_shared_experts", 1) or 1
            cfg.model.moe_shared_expert_intermediate_size = (
                _moe_inter * _n_shared or None
            )
            cfg.model.first_k_dense_replace = getattr(
                hf_config, "first_k_dense_replace", 0
            )
            cfg.model.moe_router_topk_scaling_factor = getattr(
                hf_config, "routed_scaling_factor", None
            )

    return cfg


def validate_fp32_master_adamw_config(
    *,
    strategy: str,
    sharding_strategy: str,
) -> None:
    """Validate the FSDP backend supported by FP32 master AdamW."""
    strategy = str(strategy).lower()
    sharding_strategy = str(sharding_strategy).lower()
    if (strategy, sharding_strategy) not in (
        ("fsdp", "no_shard"),
        ("fsdp2", "full_shard"),
    ):
        raise ValueError(
            "use_fp32_master_params requires FSDP1 no_shard or FSDP2 full_shard; "
            f"got strategy={strategy}, sharding_strategy={sharding_strategy}."
        )


def validate_streamed_adamw_config(
    *,
    optimizer: str = "adamw",
    strategy: str,
    use_orig_params: bool = False,
    use_fp32_master_params: bool = False,
    grad_scaler_enabled: bool = False,
    chunk_bytes: Any = None,
) -> None:
    """Validate FSDP and optimizer settings supported by ``StreamedAdamW``."""
    if str(optimizer).lower() == "muon":
        raise ValueError(
            "optim.streamed_adamw=True cannot be combined with optim.optimizer='muon'."
        )
    if str(strategy).lower() == "fsdp" and not use_orig_params:
        raise ValueError(
            "optim.streamed_adamw=True with fsdp_config.strategy=fsdp "
            "requires fsdp_config.use_orig_params=True (or strategy=fsdp2)."
        )
    if use_fp32_master_params:
        raise ValueError(
            "optim.streamed_adamw=True cannot be combined with "
            "optim.use_fp32_master_params=True because StreamedAdamW "
            "already maintains host-resident FP32 master weights."
        )
    if grad_scaler_enabled:
        raise ValueError(
            "optim.streamed_adamw=True cannot be combined with "
            "fsdp_config.grad_scaler.enabled=True."
        )
    if chunk_bytes is not None and (
        isinstance(chunk_bytes, bool) or int(chunk_bytes) <= 0
    ):
        raise ValueError(
            f"optim.streamed_adamw_chunk_bytes must be positive, got {chunk_bytes}."
        )


def validate_muon_config(
    *,
    strategy: str,
    use_fp32_master_params: bool = False,
    cpu_offload: bool = False,
    exclude_patterns: Any = None,
) -> None:
    """Validate FSDP settings supported by the hybrid Muon optimizer."""
    strategy = str(strategy).lower()
    if strategy != "fsdp2":
        raise ValueError(
            "optim.optimizer='muon' requires fsdp_config.strategy='fsdp2', "
            f"got {strategy!r}."
        )
    if use_fp32_master_params:
        raise ValueError(
            "optim.optimizer='muon' does not support use_fp32_master_params=true."
        )
    if cpu_offload:
        raise ValueError(
            "optim.optimizer='muon' does not support fsdp_config.cpu_offload=true."
        )
    if exclude_patterns is not None:
        if isinstance(exclude_patterns, (str, bytes)) or not isinstance(
            exclude_patterns, Sequence
        ):
            raise ValueError(
                "optim.muon_exclude_patterns must be a sequence of strings, "
                f"got {type(exclude_patterns).__name__} {exclude_patterns!r}."
            )
        if not all(isinstance(pattern, str) for pattern in exclude_patterns):
            raise ValueError(
                "optim.muon_exclude_patterns entries must be strings, "
                f"got {list(exclude_patterns)!r}."
            )


def validate_gradient_checkpointing_ratio(raw_ratio: Any) -> float:
    """Validate and normalize ``fsdp_config.gradient_checkpointing_ratio``.

    ``None`` defaults to ``1.0`` (full checkpointing). Non-null values must be
    finite numbers in ``(0.0, 1.0]``.
    """
    if raw_ratio is None:
        return 1.0
    if isinstance(raw_ratio, bool) or not isinstance(raw_ratio, (int, float)):
        raise ValueError(
            "fsdp_config.gradient_checkpointing_ratio must be a float in "
            f"(0.0, 1.0], got {raw_ratio!r}."
        )
    ratio = float(raw_ratio)
    if not math.isfinite(ratio) or not (0.0 < ratio <= 1.0):
        raise ValueError(
            "fsdp_config.gradient_checkpointing_ratio must be in (0.0, 1.0], "
            f"got {raw_ratio!r}."
        )
    return ratio


def _has_dedicated_actor_inference_placement(cfg: DictConfig) -> bool:
    """Return True when ``cluster.component_placement`` allocates dedicated actor inference."""
    placement = OmegaConf.select(cfg, "cluster.component_placement", default=None)
    if not isinstance(placement, Mapping):
        return False
    for raw_key in placement:
        for component in str(raw_key).split(","):
            if component.strip() in ("inference", "actor_inference"):
                return True
    return False


def _validate_use_fp32_head(cfg: DictConfig) -> None:
    """Validate ``actor.use_fp32_head`` and ``critic.use_fp32_head`` across backends."""
    actor_cfg = cfg.get("actor", None)
    raw_actor = False
    if actor_cfg is not None:
        raw_actor = actor_cfg.get("use_fp32_head", False)
        if not isinstance(raw_actor, bool):
            raise ValueError(
                f"actor.use_fp32_head must be a boolean, got {raw_actor!r}."
            )
        if raw_actor:
            task_type = OmegaConf.select(cfg, "runner.task_type", default=None)
            training_backend = actor_cfg.get("training_backend", None)
            strategy = OmegaConf.select(actor_cfg, "fsdp_config.strategy", default=None)
            if (
                training_backend != "fsdp"
                or strategy != "fsdp2"
                or task_type not in ("reasoning", "coding_online_rl")
            ):
                raise ValueError(
                    "actor.use_fp32_head=True is only supported for FSDP2 "
                    "reasoning/agentic actor configs, got "
                    f"training_backend={training_backend!r}, "
                    f"strategy={strategy!r}, task_type={task_type!r}."
                )
            if _has_dedicated_actor_inference_placement(cfg):
                inference_cfg = cfg.get("inference", None)
                inference_strategy = (
                    OmegaConf.select(
                        inference_cfg, "fsdp_config.strategy", default=None
                    )
                    if inference_cfg is not None
                    else None
                )
                if (
                    inference_strategy is None
                    or str(inference_strategy).lower() != "fsdp2"
                ):
                    raise ValueError(
                        "actor.use_fp32_head=True requires "
                        "inference.fsdp_config.strategy='fsdp2' when dedicated "
                        "FSDP inference is configured, got "
                        f"inference.fsdp_config.strategy={inference_strategy!r}."
                    )

    inference_cfg = cfg.get("inference", None)
    if inference_cfg is not None and "use_fp32_head" in inference_cfg:
        raw_inference = inference_cfg.get("use_fp32_head")
        if not isinstance(raw_inference, bool):
            raise ValueError(
                f"inference.use_fp32_head must be a boolean, got {raw_inference!r}."
            )
        if raw_inference != raw_actor:
            raise ValueError(
                "inference.use_fp32_head must match actor.use_fp32_head "
                f"(got inference={raw_inference!r}, actor={raw_actor!r}); "
                "configure actor.use_fp32_head instead."
            )

    critic_cfg = cfg.get("critic", None)
    if critic_cfg is not None:
        raw_critic = critic_cfg.get("use_fp32_head", False)
        if not isinstance(raw_critic, bool):
            raise ValueError(
                f"critic.use_fp32_head must be a boolean, got {raw_critic!r}."
            )
        if raw_critic:
            raise ValueError(
                "critic.use_fp32_head=True is not supported for critic models."
            )


def _validate_activation_cpu_offload_cfg(fsdp_cfg: DictConfig) -> None:
    """Validate ``fsdp_config.activation_cpu_offload*`` keys at config load."""
    enabled = fsdp_cfg.get("activation_cpu_offload", False)
    if not isinstance(enabled, bool):
        raise ValueError(
            f"fsdp_config.activation_cpu_offload must be a boolean, got {enabled!r}."
        )

    pin_memory = fsdp_cfg.get("activation_cpu_offload_pin_memory", True)
    if not isinstance(pin_memory, bool):
        raise ValueError(
            "fsdp_config.activation_cpu_offload_pin_memory must be a boolean, "
            f"got {pin_memory!r}."
        )

    if "activation_cpu_offload_gpu_limit_gb" in fsdp_cfg:
        raw_gpu_limit = fsdp_cfg.get("activation_cpu_offload_gpu_limit_gb")
        if (
            isinstance(raw_gpu_limit, bool)
            or not isinstance(raw_gpu_limit, (int, float))
            or not math.isfinite(float(raw_gpu_limit))
            or float(raw_gpu_limit) < 0.0
        ):
            raise ValueError(
                "fsdp_config.activation_cpu_offload_gpu_limit_gb must be a finite "
                f"non-negative number, got {raw_gpu_limit!r}."
            )

    raw_pinned_pool = fsdp_cfg.get("activation_cpu_offload_pinned_pool_gb", None)
    if raw_pinned_pool is not None and (
        isinstance(raw_pinned_pool, bool)
        or not isinstance(raw_pinned_pool, (int, float))
        or not math.isfinite(float(raw_pinned_pool))
        or float(raw_pinned_pool) < 0.0
    ):
        raise ValueError(
            "fsdp_config.activation_cpu_offload_pinned_pool_gb must be a finite "
            f"non-negative number or None, got {raw_pinned_pool!r}."
        )


def _validate_activation_cpu_offload_scope(cfg: DictConfig) -> None:
    """Restrict ``fsdp_config.activation_cpu_offload=True`` to supported FSDP actors."""
    actor_cfg = cfg.get("actor", None)
    if actor_cfg is not None:
        actor_fsdp_cfg = actor_cfg.get("fsdp_config", None)
        if actor_fsdp_cfg is not None:
            enabled = actor_fsdp_cfg.get("activation_cpu_offload", False)
            if not isinstance(enabled, bool):
                raise ValueError(
                    "actor.fsdp_config.activation_cpu_offload must be a boolean, "
                    f"got {enabled!r}."
                )
            if enabled:
                task_type = OmegaConf.select(cfg, "runner.task_type", default=None)
                training_backend = actor_cfg.get("training_backend", None)
                if training_backend != "fsdp" or task_type not in (
                    "reasoning",
                    "coding_online_rl",
                ):
                    raise ValueError(
                        "actor.fsdp_config.activation_cpu_offload=True is only "
                        "supported for FSDP reasoning/agentic actor configs, got "
                        f"training_backend={training_backend!r}, "
                        f"task_type={task_type!r}."
                    )

    critic_cfg = cfg.get("critic", None)
    if critic_cfg is not None:
        critic_fsdp_cfg = critic_cfg.get("fsdp_config", None)
        if critic_fsdp_cfg is not None:
            enabled = critic_fsdp_cfg.get("activation_cpu_offload", False)
            if not isinstance(enabled, bool):
                raise ValueError(
                    "critic.fsdp_config.activation_cpu_offload must be a boolean, "
                    f"got {enabled!r}."
                )
            if enabled:
                raise ValueError(
                    "critic.fsdp_config.activation_cpu_offload=True is not "
                    "supported for critic models."
                )


def validate_fsdp_cfg(cfg: DictConfig) -> DictConfig:
    def validate_amp_cfg(config: DictConfig) -> DictConfig:
        """Validate AMP configuration and ensure mutual exclusivity with FSDP mixed_precision."""

        param_dtype = config.mixed_precision.param_dtype
        reduce_dtype = config.mixed_precision.reduce_dtype
        buffer_dtype = config.mixed_precision.buffer_dtype

        all_none = param_dtype is None and reduce_dtype is None and buffer_dtype is None

        all_fp32 = (
            param_dtype == "fp32" and reduce_dtype == "fp32" and buffer_dtype == "fp32"
        )

        use_fsdp_mixed_precision = not (all_none or all_fp32)

        amp_autocast = config.get("amp_autocast", {})
        config.amp_autocast = {
            "enabled": amp_autocast.get("enabled", False),
            "precision": amp_autocast.get("precision", "bf16"),
        }

        grad_scaler = config.get("grad_scaler", {})
        config.grad_scaler = {
            "enabled": grad_scaler.get("enabled", False),
            "init_scale": grad_scaler.get("init_scale", None),
            "growth_interval": grad_scaler.get("growth_interval", None),
        }

        if "amp" in config:
            logging.warning(
                "fsdp_config.amp is no longer supported, use fsdp_config.amp_autocast and fsdp_config.grad_scaler instead"
            )

        if config.amp_autocast.enabled and use_fsdp_mixed_precision:
            assert False, (
                "amp_autocast should not be enabled when fsdp mixed_precision is enabled"
            )
        assert config.amp_autocast.precision in ["fp16", "bf16", "fp32"], (
            "fsdp.amp_autocast.precision must be one of ['fp16', 'bf16', 'fp32']"
        )
        return config

    OmegaConf.set_struct(cfg, True)
    with open_dict(cfg):
        cfg.fsdp_config.strategy = cfg.fsdp_config.get("strategy", "fsdp")

        cfg.fsdp_config.sharding_strategy = cfg.fsdp_config.get(
            "sharding_strategy", "full_shard"
        )
        model_type = OmegaConf.select(cfg, "model.model_type", default=None)
        if model_type is not None and str(model_type) == SupportedModel.OPENPI.value:
            sharding = (
                str(cfg.fsdp_config.sharding_strategy).strip().lower().replace("-", "_")
            )
            assert sharding == "no_shard" or (
                cfg.fsdp_config.strategy == "fsdp"
                and sharding in ("shard_grad_op", "full_shard")
            ), (
                "openpi sharded training requires actor.fsdp_config.strategy='fsdp' "
                "and sharding_strategy in ['shard_grad_op', 'full_shard']; "
                f"got strategy={cfg.fsdp_config.strategy!r}, "
                f"sharding_strategy={cfg.fsdp_config.sharding_strategy!r}."
            )

        cfg.fsdp_config.forward_prefetch = cfg.fsdp_config.get(
            "forward_prefetch", False
        )
        cfg.fsdp_config.limit_all_gathers = cfg.fsdp_config.get(
            "limit_all_gathers", False
        )
        cfg.fsdp_config.backward_prefetch = cfg.fsdp_config.get(
            "backward_prefetch", None
        )
        cfg.fsdp_config.use_orig_params = cfg.fsdp_config.get("use_orig_params", False)
        if (
            model_type is not None
            and str(model_type) == SupportedModel.OPENPI.value
            and not cfg.fsdp_config.use_orig_params
        ):
            # Dual-expert Gemma packs frozen VLM (expert-0) and trainable
            # action expert (expert-1) in the same Block. FSDP FlatParameter
            # then mixes requires_grad and rejects wrap unless
            # use_orig_params=True. The shared hybrid_engines/fsdp default is
            # False, so inherited CI/example YAMLs would otherwise fail at
            # FSDP wrap time.
            logging.info(
                "openpi requires actor.fsdp_config.use_orig_params=True "
                "because dual-expert Gemma Block mixes frozen and trainable "
                "parameters. Overriding use_orig_params=False to True."
            )
            cfg.fsdp_config.use_orig_params = True
        cfg.fsdp_config.use_liger_kernel = cfg.fsdp_config.get(
            "use_liger_kernel", False
        )

        cfg.fsdp_config.cpu_offload = cfg.fsdp_config.get("cpu_offload", False)
        cfg.fsdp_config.offload_pin_memory = cfg.fsdp_config.get(
            "offload_pin_memory", False
        )
        cfg.fsdp_config.reshard_after_forward = cfg.fsdp_config.get(
            "reshard_after_forward", True
        )
        cfg.fsdp_config.enable_gradient_accumulation = cfg.fsdp_config.get(
            "enable_gradient_accumulation", False
        )
        cfg.fsdp_config.async_save = cfg.fsdp_config.get("async_save", False)
        if not isinstance(cfg.fsdp_config.async_save, bool):
            raise ValueError(
                "fsdp_config.async_save must be a boolean, "
                f"got {cfg.fsdp_config.async_save!r}."
            )
        cfg.fsdp_config.async_save_pinned_memory = cfg.fsdp_config.get(
            "async_save_pinned_memory", True
        )
        if not isinstance(cfg.fsdp_config.async_save_pinned_memory, bool):
            raise ValueError(
                "fsdp_config.async_save_pinned_memory must be a boolean, "
                f"got {cfg.fsdp_config.async_save_pinned_memory!r}."
            )
        cfg.fsdp_config.async_save_thread_count = cfg.fsdp_config.get(
            "async_save_thread_count", 1
        )
        if (
            not isinstance(cfg.fsdp_config.async_save_thread_count, int)
            or isinstance(cfg.fsdp_config.async_save_thread_count, bool)
            or cfg.fsdp_config.async_save_thread_count < 1
        ):
            raise ValueError(
                "fsdp_config.async_save_thread_count must be an integer >= 1, "
                f"got {cfg.fsdp_config.async_save_thread_count!r}."
            )

        ckpt_ratio = validate_gradient_checkpointing_ratio(
            cfg.fsdp_config.get("gradient_checkpointing_ratio", 1.0)
        )
        if ckpt_ratio < 1.0 and not bool(
            cfg.fsdp_config.get("gradient_checkpointing", False)
        ):
            logging.warning(
                "fsdp_config.gradient_checkpointing_ratio=%s has no effect when "
                "fsdp_config.gradient_checkpointing is False.",
                ckpt_ratio,
            )
        cfg.fsdp_config.gradient_checkpointing_ratio = ckpt_ratio

        assert cfg.fsdp_config.backward_prefetch in [
            None,
            "pre",
            "post",
        ], "fsdp_config.backward_prefetch must be one of [None, 'pre', 'post']"

        # validate mixed precision config
        assert hasattr(cfg.fsdp_config, "mixed_precision"), (
            "fsdp_config.mixed_precision is required in FSDP actor configuration."
        )
        mixed_precision_config = cfg.fsdp_config.mixed_precision
        mixed_precision_config.param_dtype = mixed_precision_config.get(
            "param_dtype", None
        )
        mixed_precision_config.reduce_dtype = mixed_precision_config.get(
            "reduce_dtype", None
        )
        mixed_precision_config.buffer_dtype = mixed_precision_config.get(
            "buffer_dtype", None
        )
        cfg.fsdp_config = validate_amp_cfg(cfg.fsdp_config)
        validate_fsdp_wrapper_config(cfg.fsdp_config)

        use_fp32_head = cfg.get("use_fp32_head", False)
        if not isinstance(use_fp32_head, bool):
            raise ValueError(f"use_fp32_head must be a boolean, got {use_fp32_head!r}.")
        if use_fp32_head and cfg.fsdp_config.strategy != "fsdp2":
            raise ValueError(
                "use_fp32_head=True requires fsdp_config.strategy='fsdp2', "
                f"got {cfg.fsdp_config.strategy!r}."
            )
        _validate_activation_cpu_offload_cfg(cfg.fsdp_config)

        if model_type is not None and str(model_type) == SupportedModel.OPENPI.value:
            low_precision = any(
                torch_dtype_from_precision(mixed_precision_config[field])
                not in (None, torch.float32)
                for field in ("param_dtype", "reduce_dtype", "buffer_dtype")
            )
            if low_precision and not cfg.fsdp_config.get("mixed_precision_rules"):
                raise ValueError(
                    "OpenPI low-precision FSDP policies require mixed_precision_rules "
                    "for its FP32 modules."
                )

        optim_cfg = cfg.get("optim", None) or {}
        raw_optimizer = optim_cfg.get("optimizer", None)
        optimizer_name = (
            "adamw" if raw_optimizer is None else str(raw_optimizer).lower()
        )
        if optimizer_name not in ("adam", "adamw", "muon"):
            raise ValueError(
                f"Unsupported optim.optimizer {raw_optimizer!r}; "
                "expected 'adam', 'adamw', or 'muon'."
            )
        if optim_cfg.get("streamed_adamw", False):
            grad_scaler_cfg = cfg.fsdp_config.get("grad_scaler", None) or {}
            validate_streamed_adamw_config(
                optimizer=optimizer_name,
                strategy=cfg.fsdp_config.strategy,
                use_orig_params=bool(cfg.fsdp_config.use_orig_params),
                use_fp32_master_params=bool(
                    optim_cfg.get("use_fp32_master_params", False)
                ),
                grad_scaler_enabled=bool(grad_scaler_cfg.get("enabled", False)),
                chunk_bytes=optim_cfg.get("streamed_adamw_chunk_bytes", None),
            )
        if optimizer_name == "muon":
            validate_muon_config(
                strategy=cfg.fsdp_config.strategy,
                use_fp32_master_params=bool(
                    optim_cfg.get("use_fp32_master_params", False)
                ),
                cpu_offload=bool(cfg.fsdp_config.cpu_offload),
                exclude_patterns=optim_cfg.get("muon_exclude_patterns", None),
            )
        elif optim_cfg.get("use_fp32_master_params", False):
            validate_fp32_master_adamw_config(
                strategy=cfg.fsdp_config.strategy,
                sharding_strategy=cfg.fsdp_config.sharding_strategy,
            )

    return cfg


def validate_megatron_cfg(cfg: DictConfig) -> DictConfig:
    OmegaConf.set_struct(cfg, True)

    use_fp32_head = cfg.get("use_fp32_head", False)
    if not isinstance(use_fp32_head, bool):
        raise ValueError(f"use_fp32_head must be a boolean, got {use_fp32_head!r}.")
    if use_fp32_head:
        raise ValueError(
            "use_fp32_head=True is not supported with training_backend='megatron'."
        )
    _validate_megatron_mtp_cfg(cfg)
    with open_dict(cfg):
        if cfg.model.get("model_type") == SupportedModel.QWEN3_5.value:
            assert cfg.megatron.get("mbridge", False), (
                "Qwen3.5's Megatron model requires megatron.mbridge=True, "
                f"got {cfg.megatron.get('mbridge', False)!r}."
            )
        cfg.mcore_gpt = cfg.get("mcore_gpt", True)
        spec_name = cfg.get("spec_name", "local_gpt")
        cfg.spec_name = spec_name

        # Pad the vocab size to be divisible by this value.
        cfg.model.make_vocab_size_divisible_by = cfg.model.get(
            "make_vocab_size_divisible_by", 8
        )
        cfg.use_torch_fsdp2 = False

        # training args for megatron
        cfg.megatron.load = cfg.model.get("megatron_checkpoint", None)
        use_hf_ckpt = cfg.megatron.get("use_hf_ckpt", False)
        if cfg.megatron.load is None:
            assert use_hf_ckpt, (
                "model.megatron_checkpoint is required if use_hf_ckpt is False"
            )
        else:
            assert not use_hf_ckpt, (
                "model.megatron_checkpoint should be None if use_hf_ckpt is True"
            )
        cfg.megatron.pretrained_checkpoint = cfg.get("pretrained_checkpoint", None)
        cfg.megatron.save = None
        cfg.megatron.micro_batch_size = cfg.get("micro_batch_size", 1)
        cfg.megatron.global_batch_size = cfg.get("global_batch_size", 1)
        cfg.megatron.tp_comm_overlap_cfg = cfg.megatron.get("tp_comm_overlap_cfg", None)
        cfg.megatron.decoder_tp_comm_overlap = cfg.megatron.get(
            "decoder_tp_comm_overlap", False
        )
        cfg.megatron.timing_log_level = cfg.megatron.get(
            "timing_log_level", 0
        )  # choices=range(0,3)
        cfg.megatron.timing_log_option = cfg.megatron.get(
            "timing_log_option", "minmax"
        )  # choices=['max', 'minmax', 'all']

        # Megatron >= 0.12.0
        cfg.megatron.init_model_with_meta_device = cfg.megatron.get(
            "init_model_with_meta_device", False
        )
        cfg.megatron.use_torch_fsdp2 = cfg.megatron.get("use_torch_fsdp2", False)
        cfg.megatron.use_custom_fsdp = cfg.megatron.get("use_custom_fsdp", False)
        cfg.megatron.check_for_large_grads = cfg.megatron.get(
            "check_for_large_grads", False
        )
        cfg.megatron.ddp_num_buckets = cfg.megatron.get("ddp_num_buckets", None)
        cfg.megatron.ddp_pad_buckets_for_high_nccl_busbw = cfg.megatron.get(
            "ddp_pad_buckets_for_high_nccl_busbw", False
        )
        cfg.megatron.enable_gloo_process_groups = cfg.megatron.get(
            "enable_gloo_process_groups", True
        )

        #  megatron >= 0.15.0
        cfg.megatron.skip_train = cfg.megatron.get("skip_train", False)

        # ddp config
        cfg.megatron.check_for_nan_in_loss_and_grad = cfg.megatron.get(
            "check_for_nan_in_loss_and_grad", False
        )
        cfg.megatron.ddp_bucket_size = cfg.megatron.get("ddp_bucket_size", None)
        cfg.megatron.ddp_average_in_collective = cfg.megatron.get(
            "ddp_average_in_collective", False
        )
        cfg.megatron.accumulate_allreduce_grads_in_fp32 = cfg.megatron.get(
            "accumulate_allreduce_grads_in_fp32", True
        )

        # profiler
        cfg.megatron.use_profiler = cfg.megatron.get("use_profiler", False)
        if cfg.megatron.use_profiler:
            cfg.megatron.profiler.schedule_warmup = cfg.megatron.profiler.get(
                "schedule_warmup", 3
            )
            cfg.megatron.profiler.schedule_active = cfg.megatron.profiler.get(
                "schedule_active", 1
            )

        # distributed
        # If set, distributed ranks initialize order is changed from tp-cp-ep-dp-pp to tp-cp-ep-pp-dp.
        cfg.megatron.use_tp_pp_dp_mapping = cfg.megatron.get(
            "use_tp_pp_dp_mapping", False
        )
        # Which backend to use for distributed training. Support 'nccl' and 'gloo'
        cfg.megatron.distributed_backend = cfg.megatron.get(
            "distributed_backend", "nccl"
        )
        cfg.megatron.distributed_timeout_minutes = cfg.megatron.get(
            "distributed_timeout_minutes", 10
        )
        cfg.megatron.num_distributed_optimizer_instances = cfg.megatron.get(
            "num_distributed_optimizer_instances", 1
        )
        cfg.megatron.nccl_communicator_config_path = cfg.megatron.get(
            "nccl_communicator_config_path", None
        )
        cfg.megatron.encoder_tensor_model_parallel_size = cfg.megatron.get(
            "encoder_tensor_model_parallel_size", 0
        )
        cfg.megatron.encoder_pipeline_model_parallel_size = cfg.megatron.get(
            "encoder_pipeline_model_parallel_size", 0
        )

        # checkpoint
        cfg.megatron.rerun_mode = cfg.megatron.get(
            "rerun_mode", "disabled"
        )  # choices=['disabled', 'validate_results', 'report_stats']
        cfg.megatron.error_injection_rate = cfg.megatron.get(
            "error_injection_rate", 0
        )  # Rate at which to inject unexpected results, e.g. 1000 means once every 1000 result validations
        cfg.megatron.error_injection_type = cfg.megatron.get(
            "error_injection_type", "transient_error"
        )  # choices=['correct_result', 'transient_error', 'persistent_error']

        cfg.megatron.moe_use_upcycling = cfg.megatron.get("moe_use_upcycling", False)
        cfg.megatron.async_save = cfg.megatron.get("async_save", False)
        cfg.megatron.async_strategy = cfg.megatron.get("async_strategy", "mcore")
        assert cfg.megatron.async_strategy == "mcore", (
            "RLinf only supports megatron.async_strategy='mcore', "
            f"got {cfg.megatron.async_strategy!r}."
        )
        cfg.megatron.use_dist_ckpt = cfg.megatron.get("use_dist_ckpt", False)
        cfg.megatron.no_load_optim = cfg.megatron.get("no_load_optim", False)
        cfg.megatron.no_load_rng = cfg.megatron.get("no_load_rng", False)
        cfg.megatron.no_save_optim = cfg.megatron.get("no_save_optim", False)
        cfg.megatron.no_save_rng = cfg.megatron.get("no_save_rng", False)
        cfg.megatron.ckpt_fully_parallel_save = cfg.megatron.get(
            "ckpt_fully_parallel_save", False
        )
        # Fully parallel saves use the data-parallel group by default.
        # The expert data-parallel group (ep_dp) requires Megatron-Core >= 0.17.
        cfg.megatron.ckpt_fully_parallel_save_process_group = cfg.megatron.get(
            "ckpt_fully_parallel_save_process_group", "dp"
        )
        assert cfg.megatron.ckpt_fully_parallel_save_process_group in (
            "dp",
            "ep_dp",
        ), (
            "Expected megatron.ckpt_fully_parallel_save_process_group to be "
            f"'dp' or 'ep_dp', got {cfg.megatron.ckpt_fully_parallel_save_process_group!r}."
        )
        cfg.megatron.ckpt_fully_parallel_load_process_group = cfg.megatron.get(
            "ckpt_fully_parallel_load_process_group", "dp"
        )
        cfg.megatron.ckpt_fully_parallel_load_exchange_algo = cfg.megatron.get(
            "ckpt_fully_parallel_load_exchange_algo", "broadcast"
        )
        # This controls key mismatches when reading distributed checkpoint shards.
        # The default leaves missing requested keys to the storage backend.
        cfg.megatron.dist_ckpt_strictness = cfg.megatron.get(
            "dist_ckpt_strictness", "assume_ok_unexpected"
        )
        expected_format = "torch_dist" if cfg.megatron.use_dist_ckpt else "torch"
        cfg.megatron.ckpt_format = cfg.megatron.get("ckpt_format", expected_format)
        if cfg.megatron.async_save:
            assert cfg.megatron.use_dist_ckpt, (
                "megatron.async_save requires megatron.use_dist_ckpt=True, "
                f"got {cfg.megatron.use_dist_ckpt!r}."
            )
        assert cfg.megatron.ckpt_format == expected_format, (
            f"megatron.use_dist_ckpt={cfg.megatron.use_dist_ckpt!r} requires "
            f"megatron.ckpt_format={expected_format!r}, got {cfg.megatron.ckpt_format!r}."
        )
        cfg.megatron.save_hf_ckpt = cfg.megatron.get("save_hf_ckpt", True)
        cfg.megatron.ckpt_convert_format = cfg.megatron.get(
            "ckpt_convert_format", None
        )  # choices=[None, 'torch', 'torch_dist', 'zarr']
        cfg.megatron.auto_detect_ckpt_format = cfg.megatron.get(
            "auto_detect_ckpt_format", False
        )
        cfg.megatron.non_persistent_save_interval = cfg.megatron.get(
            "non_persistent_save_interval", None
        )
        cfg.megatron.non_persistent_ckpt_type = cfg.megatron.get(
            "non_persistent_ckpt_type", None
        )
        assert cfg.megatron.non_persistent_ckpt_type in (None, "global"), (
            "Expected megatron.non_persistent_ckpt_type to be null or 'global', "
            f"got {cfg.megatron.non_persistent_ckpt_type!r}."
        )
        cfg.megatron.non_persistent_global_ckpt_dir = cfg.megatron.get(
            "non_persistent_global_ckpt_dir", None
        )
        cfg.megatron.ckpt_convert_update_legacy_dist_opt_format = cfg.megatron.get(
            "ckpt_convert_update_legacy_dist_opt_format", False
        )
        cfg.megatron.finetune = cfg.megatron.get("finetune", False)
        cfg.megatron.ckpt_assume_constant_structure = cfg.megatron.get(
            "ckpt_assume_constant_structure", False
        )
        cfg.megatron.log_progress = cfg.megatron.get("log_progress", False)
        cfg.megatron.exit_on_missing_checkpoint = cfg.megatron.get(
            "exit_on_missing_checkpoint", True
        )
        cfg.megatron.retro_add_retriever = cfg.megatron.get(
            "retro_add_retriever", False
        )
        cfg.megatron.data_parallel_random_init = cfg.megatron.get(
            "data_parallel_random_init", False
        )
        cfg.megatron.use_tokenizer_model_from_checkpoint_args = cfg.megatron.get(
            "use_tokenizer_model_from_checkpoint_args", False
        )

        # cfg.model
        assert (
            cfg.model.get("precision", None) is not None
            and torch_dtype_from_precision(cfg.model.precision) is not None
        ), "model.precision is required"

        cfg.model.tensor_model_parallel_size = cfg.model.get(
            "tensor_model_parallel_size", 1
        )
        cfg.model.pipeline_model_parallel_size = cfg.model.get(
            "pipeline_model_parallel_size", 1
        )
        cfg.model.virtual_pipeline_model_parallel_size = cfg.model.get(
            "virtual_pipeline_model_parallel_size", None
        )
        cfg.model.pipeline_model_parallel_split_rank = cfg.model.get(
            "pipeline_model_parallel_split_rank", None
        )
        cfg.model.context_parallel_size = cfg.model.get("context_parallel_size", 1)

        cfg.model.expert_model_parallel_size = cfg.model.get(
            "expert_model_parallel_size", 1
        )

        cfg.model.expert_tensor_parallel_size = cfg.model.get(
            "expert_tensor_parallel_size", None
        )

        from rlinf.hybrid_engines.megatron.megatron_model_manager import HAVE_FUSCO

        if HAVE_FUSCO:
            assert (
                cfg.model.moe_token_dispatcher_type == "alltoall"
                and cfg.model.expert_model_parallel_size > 1
                and cfg.model.expert_tensor_parallel_size == 1
                and not cfg.model.variable_seq_lengths
            ), (
                f"FUSCO support detected. to enable FUSCO, moe_token_dispatcher_type must be 'alltoall', expert_model_parallel_size must be greater than 1, expert_tensor_parallel_size must be 1, and variable_seq_lengths must be False. get value ({cfg.model.moe_token_dispatcher_type}, {cfg.model.expert_model_parallel_size}, {cfg.model.expert_tensor_parallel_size}, {cfg.model.variable_seq_lengths})"
            )

        cfg.model.moe_grouped_gemm = cfg.model.get("moe_grouped_gemm", None)
        assert cfg.model.moe_grouped_gemm in [None, "te"], (
            f"grouped_gemm type only avail in [null, te]. get value ({cfg.model.moe_grouped_gemm})"
        )

        if (
            not getattr(cfg.megatron, "mbridge", False)
            and cfg.model.expert_tensor_parallel_size is not None
        ):
            assert (
                cfg.model.expert_tensor_parallel_size
                <= cfg.model.tensor_model_parallel_size
            ), (
                f"expert_tensor_parallel_size ({cfg.model.expert_tensor_parallel_size}) must be less than or equal to tensor_model_parallel_size ({cfg.model.tensor_model_parallel_size})"
            )

        cfg.model.position_embedding_type = cfg.model.get(
            "position_embedding_type", "learned_absolute"
        )
        cfg.model.rotary_percentage = cfg.model.get("rotary_percentage", 1.0)
        cfg.model.seq_len_interpolation_factor = cfg.model.get(
            "seq_len_interpolation_factor", None
        )
        cfg.model.rotary_base = cfg.model.get("rotary_base", 10000)
        cfg.model.share_embeddings_and_output_weights = cfg.model.get(
            "share_embeddings_and_output_weights", False
        )

        cfg.model.gradient_accumulation_fusion = cfg.model.get(
            "gradient_accumulation_fusion", True
        )
        cfg.model.masked_softmax_fusion = cfg.model.get("masked_softmax_fusion", True)
        cfg.model.persist_layer_norm = cfg.model.get("persist_layer_norm", True)

        cfg.model.padded_vocab_size = cfg.model.get("padded_vocab_size", None)
        cfg.model.use_cpu_initialization = cfg.model.get(
            "use_cpu_initialization", False
        )
        cfg.model.add_position_embedding = cfg.model.get("add_position_embedding", True)

        cfg.model.variable_seq_lengths = cfg.model.get("variable_seq_lengths", True)
        cfg.model.add_bias_linear = cfg.model.get("add_bias_linear", False)

        # optimizer config
        if cfg.optim.get("fp16", None) is None:
            cfg.optim.fp16 = (
                torch_dtype_from_precision(cfg.model.precision) == torch.float16
            )
        if cfg.optim.get("bf16", None) is None:
            cfg.optim.bf16 = (
                torch_dtype_from_precision(cfg.model.precision) == torch.bfloat16
            )
        cfg.optim.weight_decay = cfg.optim.get("weight_decay", 0.01)
        cfg.optim.overlap_param_gather_with_optimizer_step = cfg.optim.get(
            "overlap_param_gather_with_optimizer_step", False
        )
        cfg.optim.optimizer_cpu_offload = cfg.optim.get("optimizer_cpu_offload", False)
        cfg.optim.optimizer_offload_fraction = cfg.optim.get(
            "optimizer_offload_fraction", 0.0
        )
        cfg.optim.use_precision_aware_optimizer = cfg.optim.get(
            "use_precision_aware_optimizer", False
        )

        # learning rate
        cfg.lr_sched.lr = cfg.optim.get("lr", None)
        cfg.lr_sched.min_lr = cfg.lr_sched.get("min_lr", 0.0)
        # lr_decay_style choices=['constant', 'linear', 'cosine', 'inverse-square-root', 'WSD']
        cfg.lr_sched.lr_decay_style = cfg.lr_sched.get("lr_decay_style", "constant")
        # weight_decay_incr_style: Weight decay increment function. choices=['constant', 'linear', 'cosine']
        cfg.lr_sched.weight_decay_incr_style = cfg.lr_sched.get(
            "weight_decay_incr_style", "constant"
        )
        # lr_wsd_decay_style choices=['exponential', 'linear', 'cosine']
        cfg.lr_sched.lr_wsd_decay_style = cfg.lr_sched.get(
            "lr_wsd_decay_style", "exponential"
        )

        # TODO fix this
        cfg.megatron.train_iters = 100000
        # lr_decay_iters: number of iterations to decay learning rate over, defaults to train_iters
        cfg.lr_sched.lr_decay_iters = cfg.lr_sched.get("lr_decay_iters", None)
        cfg.lr_sched.lr_wsd_decay_iters = cfg.lr_sched.get("lr_wsd_decay_iters", None)
        cfg.lr_sched.lr_warmup_init = cfg.lr_sched.get("lr_warmup_init", 0.0)
        cfg.lr_sched.lr_warmup_iters = cfg.lr_sched.get("lr_warmup_iters", 0)
        cfg.lr_sched.lr_warmup_fraction = cfg.lr_sched.get("lr_warmup_fraction", None)
        cfg.lr_sched.use_checkpoint_opt_param_scheduler = cfg.lr_sched.get(
            "use_checkpoint_opt_param_scheduler", True
        )
        cfg.lr_sched.override_opt_param_scheduler = cfg.lr_sched.get(
            "override_opt_param_scheduler", False
        )

        if cfg.lr_sched.lr_decay_style == "constant":
            assert cfg.lr_sched.get("start_weight_decay") is None
            assert cfg.lr_sched.get("end_weight_decay") is None
            cfg.lr_sched.start_weight_decay = cfg.optim.weight_decay
            cfg.lr_sched.end_weight_decay = cfg.optim.weight_decay
        else:
            if not hasattr(cfg.lr_sched, "start_weight_decay"):
                raise ValueError(
                    "Error: 'start_weight_decay' is missing from 'cfg.lr_sched'"
                )
            if not hasattr(cfg.lr_sched, "end_weight_decay"):
                raise ValueError(
                    "Error: 'end_weight_decay' is missing from 'cfg.lr_sched'"
                )
            assert cfg.lr_sched.start_weight_decay is not None
            assert cfg.lr_sched.end_weight_decay is not None

        # TODO. Following args are needed for AUTO mode now, but will be removed in the future.
        cfg.megatron.transformer_impl = getattr(
            cfg.megatron, "transformer_impl", "transformer_engine"
        )
        cfg.megatron.swiglu = cfg.model.activation in ["swiglu", "fast-swiglu"]
        cfg.megatron.untie_embeddings_and_output_weights = (
            not cfg.model.share_embeddings_and_output_weights
        )
        # In RLinf, padded_vocab_size is set to hf_config.vocab_size, so make_vocab_size_divisible_by=1
        cfg.megatron.make_vocab_size_divisible_by = 1
        if cfg.model.normalization == "rmsnorm":
            cfg.megatron.normalization = "RMSNorm"

    return cfg


def _validate_psi0_eval_cfg(cfg, model_cfg, only_eval: bool) -> None:
    """Validate Psi0 + SIMPLE standalone evaluation settings."""
    assert only_eval, "Psi0 evaluation config requires an evaluation runner."
    assert cfg.rollout.get("rollout_backend", "huggingface") == "huggingface", (
        "Psi0 requires rollout.rollout_backend='huggingface'."
    )
    assert not cfg.runner.get("rtc", {}).get("enabled", False), (
        "Psi0 uses model-side RTC; runner.rtc.enabled must be false."
    )
    assert not cfg.runner.get("enable_decoupled_mode", False), (
        "Psi0 Eval does not support decoupled mode."
    )
    assert not (
        cfg.rollout.get("recompute_logprobs", False)
        or cfg.rollout.get("collect_prev_infos", False)
    ), "Psi0 evaluation requires collect_prev_infos=false and recompute_logprobs=false."

    from rlinf.envs.sim.simple.utils import SIMPLE_ACTION_CHUNK_SIZE, SIMPLE_ACTION_DIM

    psi0_cfg = model_cfg.get("psi0", {})
    plan_horizon = int(psi0_cfg.get("plan_horizon", 30))
    execution_horizon = int(model_cfg.num_action_chunks)
    overlap_horizon = int(psi0_cfg.get("overlap_horizon", 6))
    assert plan_horizon == execution_horizon + overlap_horizon, (
        "Psi0 requires plan_horizon == num_action_chunks + overlap_horizon; "
        f"got {plan_horizon} != {execution_horizon} + {overlap_horizon}."
    )
    assert (
        execution_horizon == SIMPLE_ACTION_CHUNK_SIZE
        and int(model_cfg.action_dim) == SIMPLE_ACTION_DIM
    ), (
        "Psi0 SIMPLE Eval requires actions shaped "
        f"[B, {SIMPLE_ACTION_CHUNK_SIZE}, {SIMPLE_ACTION_DIM}]."
    )
    assert psi0_cfg.get("sampler", "deterministic_euler") == "deterministic_euler", (
        "Psi0 Eval requires sampler='deterministic_euler'."
    )
    assert psi0_cfg.get("rtc", {}).get("enabled", False), (
        "Psi0 SIMPLE Eval requires psi0.rtc.enabled=true."
    )

    eval_env_cfgs = EnvLayout.env_cfgs(cfg.env.get("eval", None), "env.eval")
    assert eval_env_cfgs and all(
        env_cfg.get("env_type") == "simple" for env_cfg in eval_env_cfgs.values()
    ), "Psi0 Eval requires env_type='simple' on every eval env."


def _validate_psi0_train_cfg(cfg, model_cfg, only_eval: bool) -> None:
    """Validate Psi0 + SIMPLE PPO training settings."""
    assert not only_eval, "Psi0 training config cannot use an Eval runner."
    assert cfg.runner.get("val_check_interval", -1) <= 0, (
        "Psi0 SIMPLE requires runner.val_check_interval <= 0: evaluation "
        "during training is not supported. "
        "Use standalone evaluation for saved checkpoints."
    )
    assert cfg.rollout.get("rollout_backend", "huggingface") == "huggingface", (
        "Psi0 requires rollout.rollout_backend='huggingface'."
    )
    assert not cfg.runner.get("rtc", {}).get("enabled", False), (
        "Psi0 uses model-side RTC; runner.rtc.enabled must be false."
    )
    assert not cfg.runner.get("enable_decoupled_mode", False), (
        "Psi0 SIMPLE training does not support decoupled mode."
    )
    assert cfg.rollout.get("collect_prev_infos", False), (
        "Psi0 training requires rollout.collect_prev_infos=true."
    )
    assert not cfg.rollout.get("recompute_logprobs", False), (
        "Psi0 recomputes logprobs in the actor; rollout.recompute_logprobs must be false."
    )

    from rlinf.envs.sim.simple.utils import SIMPLE_ACTION_CHUNK_SIZE, SIMPLE_ACTION_DIM

    psi0_cfg = model_cfg.get("psi0", {})
    plan_horizon = int(psi0_cfg.get("plan_horizon", 30))
    execution_horizon = int(model_cfg.num_action_chunks)
    overlap_horizon = int(psi0_cfg.get("overlap_horizon", 6))
    assert plan_horizon == execution_horizon + overlap_horizon, (
        "Psi0 requires plan_horizon == num_action_chunks + overlap_horizon; "
        f"got {plan_horizon} != {execution_horizon} + {overlap_horizon}."
    )
    assert (
        execution_horizon == SIMPLE_ACTION_CHUNK_SIZE
        and int(model_cfg.action_dim) == SIMPLE_ACTION_DIM
    ), (
        "Psi0 SIMPLE training requires actions shaped "
        f"[B, {SIMPLE_ACTION_CHUNK_SIZE}, {SIMPLE_ACTION_DIM}]."
    )
    assert psi0_cfg.get("sampler") == "stochastic_transition", (
        "Psi0 training requires sampler='stochastic_transition'."
    )
    assert psi0_cfg.get("rtc", {}).get("enabled", False), (
        "Psi0 SIMPLE training requires psi0.rtc.enabled=true."
    )
    train_env_cfgs = EnvLayout.env_cfgs(cfg.env.get("train", None), "env.train")
    assert train_env_cfgs and all(
        env_cfg.get("env_type") == "simple" for env_cfg in train_env_cfgs.values()
    ), "Psi0 training requires env_type='simple' on every train env."
    assert cfg.algorithm.adv_type == "gae" and cfg.algorithm.loss_type == (
        "actor_critic"
    ), "Psi0 supports PPO with GAE and actor_critic loss only."
    assert model_cfg.get("add_value_head", False), (
        "Psi0 PPO requires actor.model.add_value_head=true."
    )
    assert not cfg.critic.get("use_critic_model", False), (
        "Psi0 PPO uses its model-local value head, not a separate critic model."
    )
    assert cfg.actor.fsdp_config.get("use_orig_params", False), (
        "Psi0 partial freezing requires actor.fsdp_config.use_orig_params=true."
    )


def validate_only_eval_rollout_model(model_cfg) -> None:
    """Fail fast when ``runner.only_eval`` uses a stub ``rollout.model``.

    Eval YAMLs must put a full policy spec under ``rollout.model``.
    """
    missing: list[str] = []
    if OmegaConf.select(model_cfg, "model_type", default=None) in (None, ""):
        missing.append("rollout.model.model_type")
    if OmegaConf.select(model_cfg, "num_action_chunks", default=None) is None:
        missing.append("rollout.model.num_action_chunks")

    model_type = str(OmegaConf.select(model_cfg, "model_type", default="") or "")
    if model_type == SupportedModel.OPENPI.value:
        if not OmegaConf.select(model_cfg, "openpi.config_name", default=None):
            missing.append("rollout.model.openpi.config_name")
        if OmegaConf.select(model_cfg, "openpi.task", default=None) in (None, ""):
            missing.append("rollout.model.openpi.task")
        has_num_steps = (
            OmegaConf.select(model_cfg, "num_steps", default=None) is not None
            or OmegaConf.select(model_cfg, "openpi.num_steps", default=None) is not None
        )
        if not has_num_steps:
            missing.append("rollout.model.num_steps")

    if missing:
        raise ValueError(
            "runner.only_eval=True requires a complete rollout.model "
            "(path/precision alone is not enough). Missing: " + ", ".join(missing)
        )


def validate_weight_sync_overlap_cfg(cfg):
    """Reject overlapping weight sync with a syncer that applies in pieces.

    Patch applies a synchronization in one step. Bucket yields between buckets,
    so a rollout generating concurrently could sample a model with only part of
    the new weights applied.
    """
    if not cfg.get("actor", {}).get("sync_weight_no_wait", False):
        return
    assert cfg.get("weight_syncer", {}).get("type", None) == "patch", (
        "actor.sync_weight_no_wait=true requires weight_syncer.type=patch so a "
        "rollout cannot observe a partially applied bucket sync."
    )


def validate_openwam_eval_cfg(cfg: DictConfig) -> None:
    """Validate chunk lengths and every LIBERO evaluation configuration."""
    model_cfg = cfg.rollout.model
    horizon = OmegaConf.select(model_cfg, "openwam.inference_horizon", default=None)
    chunk = (
        int(horizon)
        if horizon is not None
        else int(OmegaConf.select(model_cfg, "num_frames", default=49)) - 1
    )
    num_action_chunks = int(model_cfg.num_action_chunks)
    if chunk <= 0 or num_action_chunks <= 0:
        raise ValueError(
            "OpenWAM requires a positive generated chunk length and "
            f"num_action_chunks; got chunk={chunk}, num_action_chunks={num_action_chunks}."
        )
    if num_action_chunks != chunk:
        raise ValueError(
            "OpenWAM executes one generated chunk per step: set "
            f"rollout.model.num_action_chunks={chunk} to match "
            "rollout.model.openwam.inference_horizon (or num_frames - 1 when the "
            f"horizon is null); got num_action_chunks={num_action_chunks}."
        )
    for path, env_cfg in EnvLayout.env_cfgs(
        cfg.env.get("eval", None), "env.eval"
    ).items():
        if env_cfg.env_type != "libero":
            raise ValueError(
                f"OpenWAM evaluation supports LIBERO; got {path}.env_type={env_cfg.env_type!r}."
            )
        max_steps = env_cfg.get("max_steps_per_rollout_epoch", None)
        if max_steps is not None and int(max_steps) % num_action_chunks != 0:
            raise ValueError(
                f"{path}.max_steps_per_rollout_epoch must be a multiple of "
                f"rollout.model.num_action_chunks ({num_action_chunks}); got {max_steps}."
            )


def validate_online_lerobot_env_cfg(cfg: DictConfig) -> None:
    """Require per-step observations when online LeRobot collection is enabled.

    The collector stores one observation/action pair per environment step.
    Simulators whose ``EnvConfigPolicy`` declares
    ``skip_intermediate_renders_default`` share the field
    ``skip_intermediate_renders``; online LeRobot requires it to be false on
    every train env. Eval does not write the dataset.
    """
    enabled = bool(
        OmegaConf.select(cfg, "algorithm.dagger.online_lerobot.enabled", default=False)
    )
    if not enabled:
        return
    only_eval = (
        cfg.runner.get("only_eval", False)
        or cfg.runner.get("task_type") == "embodied_eval"
    )
    if only_eval:
        return

    from rlinf.envs import EnvRegistry
    from rlinf.envs.utils import resolve_skip_intermediate_renders

    train_env_cfgs = EnvLayout.env_cfgs(cfg.env.get("train", None), "env.train")
    env_dir = cfg.env.train.get("dir", None) or cfg.env.get("dir", None) or ".rlinf"
    for path, train_env in train_env_cfgs.items():
        manifest = _get_env_manifest(
            EnvRegistry,
            train_env.env_type,
            env_dir=train_env.get("dir", None) or env_dir,
        )
        policy = EnvRegistry.get_config_policy(manifest.name)
        if policy.skip_intermediate_renders_default is None:
            continue
        skip_intermediate_renders = resolve_skip_intermediate_renders(
            train_env,
            default=bool(policy.skip_intermediate_renders_default),
        )
        assert not skip_intermediate_renders, (
            "algorithm.dagger.online_lerobot.enabled requires "
            f"{path}.skip_intermediate_renders=False for env_type "
            f"{manifest.name!r}. Skipped intermediate renders drop the "
            "observation for each action."
        )


def validate_env_per_step_obs_cfg(cfg: DictConfig) -> None:
    """Reject explicit ``skip_intermediate_renders=True`` when per-step obs are required.

    Environments using ``resolve_skip_intermediate_renders`` default
    ``skip_intermediate_renders`` to ``False`` when ``data_collection.enabled``
    or ``short_memory`` is set. Fail fast here if a config explicitly forces
    ``skip_intermediate_renders=True`` alongside either feature.
    """
    env_root = cfg.get("env", None)
    if env_root is None:
        return

    from rlinf.envs import EnvRegistry

    root_env_dir = env_root.get("dir", None) or ".rlinf"
    for mode in ("train", "eval"):
        mode_cfg = env_root.get(mode, None)
        if mode_cfg is None:
            continue
        mode_env_dir = mode_cfg.get("dir", None) or root_env_dir
        for path, env_cfg in EnvLayout.env_cfgs(mode_cfg, f"env.{mode}").items():
            explicit_skip = OmegaConf.select(
                env_cfg, "skip_intermediate_renders", default=None
            )
            if not (explicit_skip is not None and bool(explicit_skip)):
                continue
            dc_cfg = env_cfg.get("data_collection", None)
            collect_enabled = bool(
                dc_cfg.get("enabled", False) if dc_cfg is not None else False
            )
            short_memory = env_cfg.get("short_memory", None)
            if not collect_enabled and short_memory is None:
                continue
            manifest = _get_env_manifest(
                EnvRegistry,
                env_cfg.env_type,
                env_dir=env_cfg.get("dir", None) or mode_env_dir,
            )
            policy = EnvRegistry.get_config_policy(manifest.name)
            if policy.skip_intermediate_renders_default is None:
                continue
            if collect_enabled:
                raise AssertionError(
                    f"{path}.data_collection.enabled requires "
                    f"{path}.skip_intermediate_renders=False for env_type "
                    f"{manifest.name!r}."
                )
            raise AssertionError(
                f"{path}.short_memory requires "
                f"{path}.skip_intermediate_renders=False for env_type "
                f"{manifest.name!r}."
            )


def resolve_env_mode_cfg(mode_cfg: DictConfig, path: str, env_world_size: int) -> None:
    """Lay a mode's envs out on the env workers and fill in its loop fields.

    A heterogeneous mode takes ``total_num_envs`` and the fields its envs share
    from them (``EnvLayout.mode_fields``), so rollout, actor, and runner read
    one value from the mode config as they do for a homogeneous mode.
    """
    layout = EnvLayout(mode_cfg, env_world_size, path)
    if not EnvLayout.is_heterogeneous(mode_cfg):
        return
    with open_dict(mode_cfg):
        for key, value in layout.mode_fields().items():
            if mode_cfg.get(key) is None:
                mode_cfg[key] = value
    for env_path, env_cfg in EnvLayout.env_cfgs(mode_cfg, path).items():
        assert not env_cfg.get("smooth_intervene", False), (
            f"{env_path}.smooth_intervene requires a homogeneous {path}: "
            "smoothed actions bypass the policy and cannot share a rollout "
            "batch with the policy actions of other envs."
        )


def validate_model_envs(cfg: DictConfig, model_cfg: DictConfig) -> None:
    """Validate per-env model I/O entries under ``model.envs``.

    Each entry under ``model.envs.<name>`` configures how one shared policy
    handles observations and actions for the heterogeneous env ``<name>``.
    Model-specific fields inside each entry are checked by the model's
    registered ``validate_env_cfg`` hook.
    """
    model_envs = model_cfg.get("envs", None)
    if model_envs is None:
        return
    assert isinstance(model_envs, DictConfig) and len(model_envs) > 0, (
        f"model.envs must map env names to per-env model configs, got {model_envs!r}."
    )
    only_eval = bool(
        OmegaConf.select(cfg, "runner.only_eval", default=False)
        or OmegaConf.select(cfg, "runner.task_type", default=None) == "embodied_eval"
    )
    active_modes = ("eval",) if only_eval else ("train", "eval")
    env_names: list[str] = []
    for mode in active_modes:
        mode_cfg = OmegaConf.select(cfg, f"env.{mode}", default=None)
        if mode_cfg is not None and EnvLayout.is_heterogeneous(mode_cfg):
            for name in mode_cfg[EnvLayout.ENVS_KEY]:
                name_str = str(name)
                if name_str not in env_names:
                    env_names.append(name_str)
    if only_eval:
        assert env_names, (
            "model.envs requires heterogeneous env configs under env.eval.envs."
        )
    else:
        assert env_names, (
            "model.envs requires heterogeneous env configs under env.train.envs or "
            "env.eval.envs."
        )

    from rlinf.models import validate_model_env_cfg

    for name, env_model_cfg in model_envs.items():
        name_str = str(name)
        assert name_str in env_names, (
            f"model.envs.{name_str} must name an env under "
            f"{' or '.join(f'env.{mode}.envs' for mode in active_modes)} "
            f"({env_names}), got {name_str!r}."
        )
        assert isinstance(env_model_cfg, DictConfig), (
            f"model.envs.{name_str} must be a mapping, got {env_model_cfg!r}."
        )
        validate_model_env_cfg(model_cfg, name_str, env_model_cfg)

    if (
        not only_eval
        and OmegaConf.select(cfg, "algorithm.loss_type", default=None) == "embodied_nft"
    ):
        train_cfg = OmegaConf.select(cfg, "env.train", default=None)
        if train_cfg is not None and EnvLayout.is_heterogeneous(train_cfg):
            model_env_names = {str(name) for name in model_envs}
            pool_profiles = {
                str(name) if str(name) in model_env_names else None
                for name in train_cfg[EnvLayout.ENVS_KEY]
            }
            assert len(pool_profiles) == 1, (
                "NFT training requires every training env to share one model "
                "I/O pool, so heterogeneous NFT cannot split training envs "
                f"across model.envs profiles; got {sorted(model_env_names)} "
                f"for env.train.envs {list(train_cfg[EnvLayout.ENVS_KEY])}."
            )


def validate_env_policy_fields(cfg: DictConfig, model_cfg: DictConfig) -> None:
    """Check that the policy reads every ``EnvSpec.POLICY_FIELDS`` an env config sets."""
    model_type = SupportedModel(model_cfg.model_type)
    for mode in ("train", "eval"):
        for path, env_cfg in EnvLayout.env_cfgs(
            OmegaConf.select(cfg, f"env.{mode}", default=None), f"env.{mode}"
        ).items():
            for field in EnvSpec.POLICY_FIELDS:
                readers = POLICY_FIELD_MODELS[field]
                assert env_cfg.get(field) is None or model_type in readers, (
                    f"{path}.{field} is read by model_type "
                    f"{sorted(model.value for model in readers)}, got "
                    f"{model_type.value!r}."
                )


def validate_env_training_cfg(
    cfg: DictConfig, layout: EnvLayout, *, stage_num: int, actor_world_size: int
) -> None:
    """Check the per-env training settings against the env layout.

    Args:
        cfg: The run configuration.
        layout: Layout of ``env.train``.
        stage_num: ``rollout.pipeline_stage_num``.
        actor_world_size: Number of actor workers.
    """
    algorithm_cfg = cfg.algorithm
    env_names = [spec.name for spec in layout.specs]
    for name, overrides in (algorithm_cfg.get("envs", None) or {}).items():
        assert name in env_names, (
            f"algorithm.envs.{name} must name an env under env.train.envs "
            f"{[n for n in env_names if n is not None]}, got {name!r}."
        )
        unknown = set(overrides) - set(EnvSpec.ALGORITHM_FIELDS)
        assert not unknown, (
            f"algorithm.envs.{name} may set {list(EnvSpec.ALGORITHM_FIELDS)}, "
            f"got {sorted(unknown)}."
        )
    for spec in layout.specs:
        loss_weight = spec.algorithm_cfg(algorithm_cfg).get("loss_weight", 1.0)
        assert loss_weight > 0, (
            f"Expected a positive loss_weight for {layout.spec_path(spec)}, "
            f"got {loss_weight!r}."
        )
    adv_type = algorithm_cfg.get("adv_type")
    adv_norm_scope = algorithm_cfg.get("adv_norm_scope", "env")
    assert adv_norm_scope in ("env", "all"), (
        f"algorithm.adv_norm_scope must be 'env' or 'all', got {adv_norm_scope!r}."
    )
    normalize_advantages = algorithm_cfg.get("normalize_advantages", adv_type != "raw")
    assert adv_norm_scope == "env" or (
        adv_normalizes_over_batch(adv_type) and normalize_advantages
    ), (
        "algorithm.adv_norm_scope='all' sets the scope of the batch normalization "
        "of algorithm.adv_type 'gae' or 'raw' with "
        f"normalize_advantages=True, got adv_type={adv_type!r} and "
        f"normalize_advantages={normalize_advantages}."
    )
    layout.reference_lengths(algorithm_cfg.get("env_weighting", "trajectory"))
    if adv_requires_group_baseline(
        adv_type, algorithm_cfg.get("use_reinpp_baseline", False)
    ):
        for spec in layout.specs:
            group_size = spec.algorithm_cfg(algorithm_cfg).group_size
            assert group_size > 1, (
                f"algorithm.adv_type={adv_type!r} compares each reward with its "
                f"group, so {layout.spec_path(spec)} needs group_size > 1, got "
                f"{group_size}."
            )
    if adv_type == "grpo":
        for spec in layout.specs:
            assert spec.has_loss_mask, (
                "GRPO scores each trajectory up to its first done, so "
                f"{layout.spec_path(spec)} needs auto_reset=False and "
                "ignore_terminations=False, got "
                f"auto_reset={spec.cfg.auto_reset} and "
                f"ignore_terminations={spec.cfg.ignore_terminations}."
            )

    if not EnvLayout.is_heterogeneous(cfg.env.train):
        return
    # These paths still take one value per mode for the loop fields.
    single_env_paths = {
        "runner.use_training_pipeline": cfg.runner.get("use_training_pipeline", False),
        "algorithm.dagger.online_lerobot.enabled": OmegaConf.select(
            cfg, "algorithm.dagger.online_lerobot.enabled", default=False
        ),
        "reward.use_reward_model": OmegaConf.select(
            cfg, "reward.use_reward_model", default=False
        ),
    }
    unsupported = [path for path, enabled in single_env_paths.items() if enabled]
    assert not unsupported, (
        "Heterogeneous env.train configs need each env's loop read per env, which "
        f"{unsupported} does not do; use one env configuration."
    )
    if algorithm_cfg.get("loss_type") == "embodied_nft":
        # The NFT loss averages its valid steps without per-env loss weights.
        weighted = [
            f"algorithm.envs.{name}.loss_weight"
            for name, overrides in (algorithm_cfg.get("envs", None) or {}).items()
            if "loss_weight" in overrides
        ]
        env_weighting = algorithm_cfg.get("env_weighting", "trajectory")
        assert env_weighting == "sample" and not weighted, (
            "NFT weights every valid step the same, so heterogeneous NFT needs "
            "algorithm.env_weighting='sample' and no per-env loss_weight, got "
            f"env_weighting={env_weighting!r} and {weighted}."
        )
    for spec in layout.specs:
        sources = len(spec.ranks) * stage_num
        shards_per_source = math.lcm(sources, actor_world_size) // sources
        envs_per_source = spec.cfg.total_num_envs // sources
        group_size = spec.cfg.get("group_size", 1)
        assert (
            envs_per_source % shards_per_source == 0
            and (envs_per_source // shards_per_source) % group_size == 0
        ), (
            f"Each actor takes an equal share of env.train.envs.{spec.name}, so its "
            f"{envs_per_source} envs per env worker and stage must split into "
            f"{shards_per_source} shards of whole groups of {group_size}."
        )


def validate_eval_env_cfg(
    cfg: DictConfig, env_world_size: int, stage_num: int, num_action_chunks: int
) -> int:
    """Resolve ``env.eval`` and check its env counts and horizons.

    Args:
        cfg: The run configuration.
        env_world_size: Number of env workers.
        stage_num: ``rollout.pipeline_stage_num``.
        num_action_chunks: Action chunks the policy emits per step.

    Returns:
        The number of eval envs each env worker runs per pipeline stage.
    """
    resolve_env_mode_cfg(cfg.env.eval, "env.eval", env_world_size)
    assert cfg.env.eval.total_num_envs > 0, (
        "Total number of parallel environments for evaluation must be greater than 0"
    )
    assert cfg.env.eval.total_num_envs % env_world_size == 0, (
        "Total number of parallel environments for evaluation must be divisible by the number of environment processes"
    )
    assert cfg.env.eval.total_num_envs % env_world_size % stage_num == 0, (
        "Total number of parallel environments for evaluation must be divisible by the number of environment processes and the number of pipeline stages"
    )
    assert cfg.env.eval.total_num_envs // env_world_size // stage_num > 0, (
        "env.eval.total_num_envs // env_world_size // rollout.pipeline_stage_num must be greater than 0"
    )
    eval_envs_per_stage = cfg.env.eval.total_num_envs // env_world_size // stage_num
    for env_path, eval_env_cfg in EnvLayout.env_cfgs(cfg.env.eval, "env.eval").items():
        group_size = eval_env_cfg.get("group_size", 1)
        assert eval_envs_per_stage % group_size == 0, (
            "env.eval.total_num_envs // env_world_size // rollout.pipeline_stage_num "
            f"must be divisible by {env_path}.group_size"
        )
        assert eval_env_cfg.max_steps_per_rollout_epoch % num_action_chunks == 0, (
            f"{env_path}.max_steps_per_rollout_epoch must be divisible by "
            f"actor.model.num_action_chunks ({num_action_chunks}), got "
            f"{eval_env_cfg.max_steps_per_rollout_epoch}."
        )
    return eval_envs_per_stage


def validate_refl_cfg(cfg: DictConfig) -> None:
    """Validate ReFL sampling and the sample budget of each runner step."""
    rollout_backend = (
        OmegaConf.select(cfg, "rollout.rollout_backend", default="huggingface")
        or "huggingface"
    )
    if rollout_backend != "huggingface":
        raise ValueError(
            "ReFL requires rollout.rollout_backend='huggingface', "
            f"got {rollout_backend!r}."
        )
    if cfg.env.get("train") is not None:
        raise ValueError("ReFL reads actor.refl_data; expected env.train=null.")
    if cfg.actor.refl_data.type != "visual.prompt_dataset":
        raise ValueError("ReFL requires actor.refl_data.type=visual.prompt_dataset.")
    if cfg.algorithm.update_epoch != 1 or cfg.algorithm.group_size != 1:
        raise ValueError("ReFL requires update_epoch=1 and group_size=1.")
    if cfg.runner.get("use_training_pipeline", False) or cfg.runner.get(
        "overlap_env_bootstrap", False
    ):
        raise ValueError(
            "ReFL does not use the embodied training pipeline or env bootstrap."
        )
    if (cfg.get("reward") or {}).get("use_reward_model", False):
        raise ValueError("ReFL uses actor.refl_reward_model, not a reward worker.")
    sample_count = cfg.actor.refl_samples_per_step
    batch_size = cfg.actor.global_batch_size
    if batch_size <= 0 or sample_count <= 0 or sample_count % batch_size:
        raise ValueError(
            f"ReFL samples per step ({sample_count}) must be a positive "
            f"multiple of actor.global_batch_size ({batch_size})."
        )


_ROLLOUT_MATCH_ACTOR_PRECISION_MODELS = (SupportedModel.OPENPI,)


def _parse_rollout_match_actor_precision(cfg: DictConfig) -> bool:
    rollout_cfg = cfg.get("rollout") or {}
    match_actor_precision = rollout_cfg.get("match_actor_precision", False)
    if not isinstance(match_actor_precision, bool):
        raise ValueError(
            "Expected a boolean for rollout.match_actor_precision, "
            f"got {match_actor_precision!r}."
        )
    return match_actor_precision


def _validate_rollout_precision_cfg(
    cfg: DictConfig, model_type: Optional[SupportedModel | str], only_eval: bool
) -> None:
    if not _parse_rollout_match_actor_precision(cfg):
        return
    rollout_cfg = cfg.get("rollout") or {}

    if only_eval:
        raise ValueError(
            "rollout.match_actor_precision=True is not supported when only_eval=True "
            "or task_type='embodied_eval'."
        )
    if model_type not in _ROLLOUT_MATCH_ACTOR_PRECISION_MODELS:
        supported = ", ".join(m.value for m in _ROLLOUT_MATCH_ACTOR_PRECISION_MODELS)
        got = model_type.value if isinstance(model_type, SupportedModel) else model_type
        raise ValueError(
            f"rollout.match_actor_precision=True currently only supports {supported}, "
            f"got model_type={got!r}."
        )
    if rollout_cfg.get("rollout_backend", "huggingface") != "huggingface":
        raise ValueError(
            "rollout.match_actor_precision=True requires "
            "rollout.rollout_backend='huggingface'."
        )
    actor_cfg = cfg.get("actor")
    if actor_cfg is None or actor_cfg.get("training_backend") != "fsdp":
        raise ValueError(
            "rollout.match_actor_precision=True requires actor.training_backend='fsdp'."
        )

    from rlinf.hybrid_engines.fsdp.mixed_precision import (
        has_root_forward_input_cast,
        normalize_fsdp_strategy,
    )

    fsdp_cfg = actor_cfg.get("fsdp_config") or {}
    strategy = normalize_fsdp_strategy(fsdp_cfg)
    if strategy != "fsdp":
        raise ValueError(
            "rollout.match_actor_precision=True currently only supports "
            f"actor.fsdp_config.strategy='fsdp', got {strategy!r}."
        )
    if OmegaConf.select(cfg, "actor.fsdp_config.amp_autocast.enabled", default=False):
        raise ValueError(
            "rollout.match_actor_precision=True requires "
            "actor.fsdp_config.amp_autocast.enabled=False."
        )
    if has_root_forward_input_cast(fsdp_cfg.get("mixed_precision")):
        raise ValueError(
            "rollout.match_actor_precision=True with a root mixed_precision.param_dtype "
            "requires actor.fsdp_config.mixed_precision.cast_root_forward_inputs=False "
            "and cast_forward_inputs=False."
        )

    weight_syncer_cfg = cfg.get("weight_syncer") or {}
    if weight_syncer_cfg.get("type", "bucket") == "bucket":
        from rlinf.utils.utils import normalize_dtype

        bucket_dtype = OmegaConf.select(
            cfg, "weight_syncer.bucket.bucket_dtype", default=None
        )
        try:
            resolved_bucket_dtype = normalize_dtype(bucket_dtype)
        except TypeError as exc:
            raise ValueError(
                "rollout.match_actor_precision=True with bucket weight sync requires "
                "weight_syncer.bucket.bucket_dtype to be null or fp32, "
                f"got {bucket_dtype!r}."
            ) from exc
        if resolved_bucket_dtype not in (None, torch.float32):
            raise ValueError(
                "rollout.match_actor_precision=True with bucket weight sync requires "
                "weight_syncer.bucket.bucket_dtype to be null or fp32, "
                f"got {bucket_dtype!r}."
            )

    actor_model_cfg = actor_cfg.model
    rollout_model_cfg = rollout_cfg.get("model") or {}
    actor_precision = torch_dtype_from_precision(actor_model_cfg.get("precision", None))
    if "precision" in rollout_model_cfg:
        rollout_precision = torch_dtype_from_precision(
            rollout_model_cfg.get("precision")
        )
        if rollout_precision != actor_precision:
            raise ValueError(
                "rollout.match_actor_precision=True requires rollout.model.precision "
                f"({rollout_model_cfg.get('precision')!r}) to match "
                f"actor.model.precision ({actor_model_cfg.get('precision')!r})."
            )
    if model_type == SupportedModel.OPENPI:
        rollout_openpi_cfg = rollout_model_cfg.get("openpi") or {}
        if "embed_dtype" in rollout_openpi_cfg:
            from rlinf.models.embodiment.openpi import resolve_openpi_embed_dtype

            rollout_embed = rollout_openpi_cfg.get("embed_dtype")
            actor_embed = OmegaConf.select(
                cfg, "actor.model.openpi.embed_dtype", default=None
            )
            actor_embed_dtype = resolve_openpi_embed_dtype(actor_embed, actor_precision)
            rollout_embed_dtype = resolve_openpi_embed_dtype(
                rollout_embed, actor_precision
            )
            if rollout_embed_dtype != actor_embed_dtype:
                raise ValueError(
                    "rollout.match_actor_precision=True requires "
                    f"rollout.model.openpi.embed_dtype ({rollout_embed!r}) to match "
                    f"actor effective embed_dtype ({actor_embed_dtype})."
                )


def validate_embodied_sglang_weight_sync_cfg(cfg: DictConfig) -> None:
    """Validate incremental updates to resident, unsharded serving parameters."""
    syncer = cfg.get("weight_syncer")
    if syncer is None:
        return
    if normalize_fp32_modules(
        cfg.rollout.get("sync_fp32_modules", None),
        field_name="rollout.sync_fp32_modules",
    ):
        raise ValueError(
            "rollout.sync_fp32_modules is not supported when weight_syncer is "
            "configured (patch weight syncer already preserves receiver parameter dtypes)."
        )
    if syncer.get("type") != "patch":
        raise ValueError("Embodied SGLang weight_syncer must have type='patch'")
    patch = syncer.get("patch") or {}
    init = patch.get("init_sync") or {}
    if not init.get("enabled", False) or init.get("prefixes") is not None:
        raise ValueError(
            "SGLang patch sync requires init_sync.enabled=true and prefixes=null "
            "to establish the complete serving weight baseline"
        )
    server = cfg.rollout.sglang.get("server") or {}
    if server.get("quantization") is not None:
        raise ValueError("SGLang patch sync requires unquantized serving weights")
    tp_size = server.get("tp_size")
    if tp_size is not None and int(tp_size) != 1:
        raise ValueError(
            "SGLang patch sync requires tp_size=1; omit weight_syncer to use "
            "full weight synchronization with tensor parallelism"
        )
    if server.get("dit_cpu_offload", False) or server.get(
        "dit_layerwise_offload", False
    ):
        raise ValueError("SGLang patch sync requires resident serving weights")


def validate_embodied_cfg(cfg):
    with open_dict(cfg.rollout):
        cfg.rollout.rollout_backend = cfg.rollout.get("rollout_backend", "huggingface")
    _validate_sync_fp32_modules_cfg(cfg.rollout, cfg.get("actor", None))
    if cfg.rollout.rollout_backend == "sglang":
        if cfg.rollout.get("sglang") is None:
            raise ValueError(
                "Embodied SGLang requires a rollout.sglang configuration block, "
                "got rollout.sglang=None."
            )
        with open_dict(cfg.rollout.sglang):
            cfg.rollout.sglang.backend_type = cfg.rollout.sglang.get(
                "backend_type", "server"
            )
        if cfg.rollout.sglang.backend_type != "server":
            raise ValueError(
                "Embodied SGLang requires backend_type='server', got "
                f"{cfg.rollout.sglang.backend_type!r}"
            )
        with open_dict(cfg):
            if cfg.get("session_server", None) is None:
                cfg.session_server = {"enable": True}
            elif cfg.session_server.get("enable", None) is None:
                cfg.session_server.enable = True
        if not bool(cfg.session_server.enable):
            raise ValueError(
                "Embodied SGLang requires session_server.enable=true, got "
                f"{cfg.session_server.enable!r}."
            )
    validate_session_server_cfg(cfg)
    only_eval = (
        cfg.runner.get("only_eval", False)
        or cfg.runner.get("task_type") == "embodied_eval"
    )
    if cfg.rollout.rollout_backend == "sglang" and not only_eval:
        validate_embodied_sglang_weight_sync_cfg(cfg)
    if only_eval:
        validate_only_eval_rollout_model(cfg.rollout.model)
    else:
        assert OmegaConf.select(cfg, "rollout.model.envs", default=None) is None, (
            "Set per-env model profiles under actor.model.envs during training; "
            "rollout.model.envs is only read when runner.only_eval=True or "
            "runner.task_type='embodied_eval'."
        )
        _inherit_rollout_model_path(cfg.get("rollout", None), cfg.get("actor", None))
    model_cfg = cfg.rollout.model if only_eval else cfg.actor.model
    algorithm_cfg = cfg.get("algorithm", {}) or {}
    if not only_eval and cfg.get("algorithm", None) is not None:
        _validate_ppo_clip_cfg(cfg.algorithm)
    if not only_eval and algorithm_cfg.get("loss_type") == "embodied_refl":
        validate_refl_cfg(cfg)
    model_type = SupportedModel(model_cfg.model_type)
    assert model_type in EMBODIED_MODEL or model_type in DIFFUSION_MODELS, (
        f"Model type: '{model_cfg.model_type}' is not supported by the embodied runner. "
        f"Supported embodied models: {sorted([x.value for x in EMBODIED_MODEL])}; "
        f"supported diffusion models: {sorted([x.value for x in DIFFUSION_MODELS])}."
    )
    if model_type == SupportedModel.OPENWAM:
        if not only_eval:
            raise ValueError(
                "OpenWAM supports supervised fine-tuning (runner.task_type=sft) and "
                "evaluation (runner.task_type=embodied_eval or runner.only_eval=True) "
                "only; RL training with the OpenWAM policy is not implemented."
            )
        validate_openwam_eval_cfg(cfg)

    _validate_rollout_precision_cfg(cfg, model_type, only_eval)
    if not only_eval and (
        algorithm_cfg.get("kl_clip_target") is not None
        or algorithm_cfg.get("kl_stop") is not None
    ):
        from rlinf.models import validate_model_kl_cfg

        validate_model_kl_cfg(cfg, model_type, only_eval=only_eval)
    validate_env_policy_fields(cfg, model_cfg)
    validate_model_envs(cfg, model_cfg)
    for index, adapter in enumerate(model_cfg.get("merged_loras", None) or []):
        assert adapter.get("path"), (
            f"Expected merged_loras[{index}] of the model config to set path, "
            f"got {adapter!r}."
        )
    if algorithm_cfg.get("loss_type") == "prefix_off_policy":
        observed = get_model_obs_contract(model_type)
        assert observed == ObsContract.PREFIX, (
            "algorithm.loss_type=prefix_off_policy requires a policy with "
            f"obs_contract={ObsContract.PREFIX.value}, but "
            f"model_type={model_type.value!r} declares "
            f"obs_contract={observed.value}."
        )
        for path in ("actor_head.name", "critic_head.name"):
            assert OmegaConf.select(model_cfg, path, default=None), (
                "prefix_policy requires actor.model." + path
            )
        from rlinf.algorithms.prefix_off_policy import (
            build_prefix_off_policy_algorithm,
        )

        if not only_eval:
            build_prefix_off_policy_algorithm(cfg)
    if model_type == SupportedModel.OPENPI:
        if only_eval and model_cfg.openpi.get("short_memory", False):
            eval_env_cfgs = EnvLayout.env_cfgs(cfg.env.get("eval", None), "env.eval")
            for env_path, env_cfg in eval_env_cfgs.items():
                assert env_cfg.get("short_memory") is not None, (
                    "rollout.model.openpi.short_memory=True requires "
                    f"{env_path}.short_memory; got no environment history configuration."
                )
    for split in ("train", "eval"):
        for env_path, env_cfg in EnvLayout.env_cfgs(
            cfg.get("env", {}).get(split), f"env.{split}"
        ).items():
            if env_cfg.get("env_type") != "world_model":
                continue
            for env_key, model_key in (
                ("chunk", "num_action_chunks"),
                ("action_dim", "action_dim"),
            ):
                env_value = env_cfg.get(env_key)
                model_value = model_cfg.get(model_key)
                if env_value is not None and env_value != model_value:
                    raise ValueError(
                        f"Expected {env_path}.{env_key} to equal the policy's "
                        f"{model_key} ({model_value}), got {env_value}."
                    )
    if model_type == SupportedModel.PSI0:
        assert cfg.rollout.pipeline_stage_num == 1, (
            "Psi0 SIMPLE requires rollout.pipeline_stage_num=1: "
            "each rollout worker supports one environment and RTC stream."
        )
        if only_eval:
            _validate_psi0_eval_cfg(cfg, model_cfg, only_eval)
        else:
            _validate_psi0_train_cfg(cfg, model_cfg, only_eval)

    if model_type == SupportedModel.LINGBOTVLAV2:
        if model_cfg.get("is_sft", False) or cfg.rollout.model.get("is_sft", False):
            raise ValueError(
                "Expected is_sft=false for LingBot-VLA V2 PPO and evaluation."
            )
        # V2 always computes in bf16; only the FSDP actor stores fp32 weights,
        # because the rollout has no FSDP cast to bring them back to bf16.
        rollout_precision = cfg.rollout.model.get("precision", model_cfg.precision)
        if torch_dtype_from_precision(rollout_precision) != torch.bfloat16:
            raise ValueError(
                "Expected rollout.model.precision=bf16 for LingBot-VLA V2, "
                f"got {rollout_precision!r}."
            )
    if model_type == SupportedModel.LINGBOTVLAV2 and not only_eval:
        if algorithm_cfg.reward_type != "chunk_level":
            raise ValueError(
                "LingBot-VLA V2 predicts one value per action chunk; expected "
                "algorithm.reward_type=chunk_level, got "
                f"{algorithm_cfg.reward_type!r}."
            )
        from rlinf.models.embodiment.lingbotvlav2.lingbotvlav2_config import (
            validate_actor_fsdp,
        )

        validate_actor_fsdp(cfg.actor)

    if not only_eval and algorithm_cfg.get("recompute_logprobs", False):
        # The actor-side recompute reshapes flat logprobs by ``action_dim`` for
        # the OpenVLA family and LingBot-VLA V2. OpenPI already returns the
        # action-token layout. GR00T rescores inside its training forward.
        assert model_type in [
            SupportedModel.OPENVLA,
            SupportedModel.OPENVLA_OFT,
            SupportedModel.OPENPI,
            SupportedModel.LINGBOTVLAV2,
        ], (
            f"algorithm.recompute_logprobs supports "
            f"{[SupportedModel.OPENVLA.value, SupportedModel.OPENVLA_OFT.value, SupportedModel.OPENPI.value, SupportedModel.LINGBOTVLAV2.value]}, "
            f"got '{model_cfg.model_type}'."
        )
        assert algorithm_cfg.get("adv_type", None) != "opd", (
            "algorithm.recompute_logprobs is not supported with adv_type=opd."
        )
    for bootstrap_flag in ("batch_bootstrap_inference", "value_only_bootstrap"):
        flag_value = cfg.rollout.get(bootstrap_flag, False)
        if not isinstance(flag_value, bool):
            raise ValueError(
                f"Expected bool for rollout.{bootstrap_flag}, got {flag_value!r}."
            )
    rollout_backend = cfg.rollout.get("rollout_backend", "huggingface")
    if (
        cfg.rollout.get("batch_bootstrap_inference", False)
        or cfg.rollout.get("value_only_bootstrap", False)
    ) and rollout_backend != "huggingface":
        raise ValueError(
            "rollout.batch_bootstrap_inference and rollout.value_only_bootstrap "
            "require rollout.rollout_backend='huggingface'."
        )
    if rollout_backend == "phyai":
        phyai_cfg = cfg.rollout.get("phyai", {})
        serving_mode = phyai_cfg.get("serving_mode", "engine")
        assert serving_mode in {"engine", "gateway"}, (
            "Expected rollout.phyai.serving_mode in "
            "('engine', 'gateway'), "
            f"got {serving_mode!r}."
        )
        model_name = phyai_cfg.get("model_name", "pi05")
        assert isinstance(model_name, str) and model_name.strip(), (
            f"Expected a nonempty rollout.phyai.model_name, got {model_name!r}."
        )
        if serving_mode == "gateway":
            assert only_eval, (
                "rollout.phyai.serving_mode='gateway' requires runner.only_eval=True."
            )
            max_batch_size = phyai_cfg.get("max_batch_size", None)
            if max_batch_size is not None:
                assert (
                    isinstance(max_batch_size, int)
                    and not isinstance(max_batch_size, bool)
                    and max_batch_size > 0
                ), (
                    "Expected positive int or None for rollout.phyai.max_batch_size, "
                    f"got {max_batch_size!r}."
                )
            gateway_url = phyai_cfg.get("gateway_url")
            missing_auto_launch = []
            server_cfg = phyai_cfg.get("server")
            if not isinstance(server_cfg, (dict, DictConfig)) or not server_cfg:
                missing_auto_launch.append("server")
            for field in ("checkpoint_dir", "tokenizer_dir"):
                if not (
                    isinstance(phyai_cfg.get(field), str)
                    and phyai_cfg.get(field).strip()
                ):
                    missing_auto_launch.append(field)
            assert (
                isinstance(gateway_url, str) and gateway_url.strip()
            ) or not missing_auto_launch, (
                "Expected a nonempty rollout.phyai.gateway_url or the automatic "
                "Gateway launch fields (server, checkpoint_dir, "
                f"tokenizer_dir); missing {missing_auto_launch}."
            )
            if not (isinstance(gateway_url, str) and gateway_url.strip()):
                assert max_batch_size is not None, (
                    "Automatic PhyAI Gateway launch requires a positive "
                    "rollout.phyai.max_batch_size."
                )
    # Only the HF rollout worker serves each env configuration on its own loop.
    listed = [
        f"env.{mode}.envs"
        for mode in ("train", "eval")
        if EnvLayout.is_heterogeneous(
            OmegaConf.select(cfg, f"env.{mode}", default=None) or {}
        )
    ]
    assert rollout_backend == "huggingface" or not listed, (
        "Expected one env configuration per mode for "
        f"rollout.rollout_backend={rollout_backend!r}, got envs listed under "
        f"{listed}; only rollout_backend='huggingface' runs listed envs."
    )
    if rollout_backend == "phyai":
        assert model_type == SupportedModel.OPENPI, (
            "Expected model_type='openpi' for rollout_backend='phyai', "
            f"got {model_cfg.model_type!r}."
        )
        openpi_cfg = model_cfg.get("openpi", {})
        openpi_task = str(openpi_cfg.get("task", "sft") or "sft").lower()
        assert openpi_task != "cfg", (
            "rollout_backend='phyai' does not support OpenPI CFG guidance "
            "(openpi.task='cfg'); use rollout_backend='huggingface'."
        )
        assert model_cfg.get("pi05", True), (
            "Expected model.pi05=True for rollout_backend='phyai', "
            f"got {model_cfg.get('pi05')!r}."
        )
        assert openpi_cfg.get("config_name", ""), (
            "Expected a non-empty model.openpi.config_name for "
            f"rollout_backend='phyai', got {openpi_cfg.get('config_name')!r}."
        )
        expected_variants = {
            "paligemma_variant": "gemma_2b",
            "action_expert_variant": "gemma_300m",
        }
        for field, expected in expected_variants.items():
            configured = openpi_cfg.get(field, expected)
            assert configured == expected, (
                f"Expected model.openpi.{field}={expected!r} for "
                f"rollout_backend='phyai', got {configured!r}."
            )
        num_images = openpi_cfg.get("num_images_in_input", 3)
        assert 1 <= num_images <= 3, (
            "Expected model.openpi.num_images_in_input in [1, 3] for "
            f"rollout_backend='phyai', got {num_images}."
        )
        if not only_eval:
            loss_type = algorithm_cfg.get("loss_type")
            assert loss_type not in {
                "embodied_dagger",
                "rlt_ac",
                "rlt_td3",
                "prefix_off_policy",
            }, (
                "Expected an algorithm.loss_type other than embodied_dagger, rlt_ac, "
                "rlt_td3, or "
                f"prefix_off_policy for rollout_backend='phyai', got {loss_type!r}."
            )
            adv_type = algorithm_cfg.get("adv_type")
            assert adv_type != "opd", (
                "Expected an algorithm.adv_type other than 'opd' for "
                f"rollout_backend='phyai', got {adv_type!r}."
            )
            syncer_type = cfg.weight_syncer.get("type")
            assert syncer_type == "bucket", (
                "Expected weight_syncer.type='bucket' for rollout_backend='phyai', "
                f"got {syncer_type!r}."
            )
            assert num_images == 2, (
                "Expected actor.model.openpi.num_images_in_input=2 for PhyAI "
                f"training, got {num_images}."
            )
            assert model_cfg.get("add_value_head", False), (
                "Expected actor.model.add_value_head=True for PhyAI training, "
                f"got {model_cfg.get('add_value_head')!r}."
            )
            assert openpi_cfg.get("value_after_vlm", False), (
                "Expected actor.model.openpi.value_after_vlm=True for PhyAI "
                f"training, got {openpi_cfg.get('value_after_vlm')!r}."
            )
            value_vlm_mode = openpi_cfg.get("value_vlm_mode", "mean_token")
            assert value_vlm_mode == "mean_token", (
                "Expected actor.model.openpi.value_vlm_mode='mean_token' for "
                f"PhyAI training, got {value_vlm_mode!r}."
            )
            assert not openpi_cfg.get("joint_logprob", False), (
                "Expected actor.model.openpi.joint_logprob=False for PhyAI "
                f"training, got {openpi_cfg.get('joint_logprob')!r}."
            )
            noise_method = openpi_cfg.get("noise_method", "flow_ode")
            assert noise_method in {"flow_ode", "flow_sde"}, (
                "Expected actor.model.openpi.noise_method 'flow_ode' or "
                f"'flow_sde' for PhyAI training, got {noise_method!r}."
            )
            noise_level = float(openpi_cfg.get("noise_level", 0.0))
            assert math.isfinite(noise_level) and noise_level >= 0, (
                "Expected a finite, non-negative actor.model.openpi.noise_level "
                f"for PhyAI training, got {noise_level}."
            )
    with open_dict(cfg):
        cfg.runner.val_check_interval = cfg.runner.get("val_check_interval", -1)
    enable_eval = cfg.runner.val_check_interval > 0 or only_eval

    with open_dict(cfg):
        if enable_eval:
            assert cfg.env.get("eval", None) is not None, (
                "env.eval config is required when runner.val_check_interval > 0, "
                "runner.only_eval=True, or "
                "runner.task_type=embodied_eval."
            )
            for eval_env_cfg in EnvLayout.env_cfgs(cfg.env.eval, "env.eval").values():
                eval_env_cfg.group_size = eval_env_cfg.get("group_size", 1)
                eval_env_cfg.early_stop_on_done = bool(
                    eval_env_cfg.get("early_stop_on_done", False)
                )
        for mode, legacy_key in (
            ("train", "rollout_epoch"),
            ("eval", "eval_rollout_epoch"),
        ):
            legacy_value = algorithm_cfg.get(legacy_key, None)
            if legacy_value is not None:
                logging.warning(
                    f"algorithm.{legacy_key} is deprecated; use "
                    f"env.{mode}.rollout_epoch instead."
                )
            for env_cfg in EnvLayout.env_cfgs(
                cfg.env.get(mode, None), f"env.{mode}"
            ).values():
                env_cfg.rollout_epoch = env_cfg.get(
                    "rollout_epoch", 1 if legacy_value is None else legacy_value
                )
        if cfg.rollout.get("sampling_params", None) is None:
            if algorithm_cfg.get("sampling_params", None) is not None:
                logging.warning(
                    "algorithm.sampling_params is deprecated for embodied tasks; use "
                    "rollout.sampling_params instead."
                )
                cfg.rollout.sampling_params = OmegaConf.create(
                    OmegaConf.to_container(algorithm_cfg.sampling_params, resolve=False)
                )
        elif algorithm_cfg.get("sampling_params", None) is not None:
            logging.warning(
                "algorithm.sampling_params is deprecated for embodied tasks; use "
                "rollout.sampling_params instead."
            )
        sampling_params = cfg.rollout.get("sampling_params", None)
        if sampling_params is not None:
            sampling_params.do_sample = sampling_params.get("do_sample", True)
            sampling_params.temperature_train = sampling_params.get(
                "temperature_train", sampling_params.get("temperature", 1.0)
            )
            sampling_params.temperature_eval = sampling_params.get(
                "temperature_eval", sampling_params.get("temperature", 0.0)
            )
            sampling_params.top_k = sampling_params.get("top_k", 0)
            sampling_params.top_p = sampling_params.get("top_p", 1.0)
            sampling_params.repetition_penalty = sampling_params.get(
                "repetition_penalty", 1.0
            )
            if sampling_params.get("max_new_tokens", None) is None:
                sampling_params.max_new_tokens = cfg.rollout.get("max_new_tokens", None)
        if algorithm_cfg.get("length_params", None) is not None:
            logging.warning(
                "algorithm.length_params is deprecated for embodied tasks; use "
                "rollout.sampling_params.max_new_tokens instead."
            )
            if sampling_params is None:
                cfg.rollout.sampling_params = OmegaConf.create({})
                sampling_params = cfg.rollout.sampling_params
            if sampling_params.get("max_new_tokens", None) is None:
                sampling_params.max_new_tokens = algorithm_cfg.length_params.get(
                    "max_new_token", None
                )

        if not only_eval:
            _validate_importance_sampling_cfg(algorithm_cfg)
            if algorithm_cfg.get("recompute_logprobs", False):
                assert not cfg.runner.get("use_training_pipeline", False), (
                    "algorithm.recompute_logprobs is not supported with "
                    "runner.use_training_pipeline=True."
                )

    if not only_eval and cfg.runner.get("use_training_pipeline", False):
        assert cfg.algorithm.adv_type == "gae", (
            "algorithm.adv_type only supports 'gae' now"
            "when runner.use_training_pipeline is True."
        )

    if not only_eval:
        loss_type = cfg.algorithm.loss_type
        loss_spec = _get_policy_loss_spec(loss_type)
        if loss_spec is not None and loss_spec.requires_value_head:
            add_value_head = cfg.actor.model.get("add_value_head", False)
            assert add_value_head, (
                f"When using algorithm.loss_type={loss_type!r}, "
                f"actor.model.add_value_head must be True. "
                f"Current value: {add_value_head}"
            )

    # MolmoAct2 caches an action queue per batch index inside the LeRobot policy.
    # Pipeline stages hand the same indices to different environments on
    # alternating calls, so one env would execute another env's queued actions.
    if model_type == SupportedModel.MOLMOACT2:
        assert cfg.rollout.pipeline_stage_num == 1, (
            "model_type 'molmoact2' requires rollout.pipeline_stage_num to be 1, "
            f"got {cfg.rollout.pipeline_stage_num}: the policy keys its "
            "per-environment action queues by batch index, which pipeline stages "
            "reuse across environments."
        )

    # process num-envs
    component_placement = EmbodiedComponentPlacement(cfg, Cluster())
    stage_num = cfg.rollout.pipeline_stage_num
    env_world_size = component_placement.get_world_size("env")
    if model_type == SupportedModel.PSI0:
        assert component_placement.get_world_size("rollout") == env_world_size, (
            "Psi0 SIMPLE requires equal env and rollout worker counts: "
            "each rollout worker maintains RTC state for one environment."
        )
        psi0_mode = "eval" if only_eval else "train"
        psi0_total_num_envs = sum(
            env_cfg.total_num_envs
            for env_cfg in EnvLayout.env_cfgs(
                cfg.env[psi0_mode], f"env.{psi0_mode}"
            ).values()
        )
        assert psi0_total_num_envs == env_world_size, (
            "Psi0 SIMPLE requires exactly one environment per EnvWorker: "
            f"total_num_envs must equal the environment worker count ({env_world_size}), "
            f"got {psi0_total_num_envs}."
        )

    if not only_eval:
        # Every embodied step carries its trajectory's and env's loss weight,
        # which the losses average over all steps, as token-mean does.
        loss_agg_func = algorithm_cfg.get("loss_agg_func", "token-mean")
        assert loss_agg_func == "token-mean", (
            "Embodied losses average every step with its loss_mask_ratio weight, "
            f"so algorithm.loss_agg_func must be 'token-mean', got {loss_agg_func!r}."
        )

    if not only_eval and algorithm_cfg.get("loss_type") == "embodied_art":
        assert not EnvLayout.is_heterogeneous(cfg.env.train), (
            "DiffusionART expects one env configuration, got envs "
            f"{list(cfg.env.train.envs)} under env.train.envs."
        )
        assert not algorithm_cfg.get("filter_rewards", False), (
            "DiffusionART requires algorithm.filter_rewards=False; got True."
        )
        assert model_type in DIFFUSION_MODELS or model_type == SupportedModel.OPENPI, (
            "algorithm.loss_type='embodied_art' requires SD3, Wan, or OpenPi."
        )
        action_art = model_type == SupportedModel.OPENPI
        if action_art:
            validate_openpi_art_cfg(cfg)
        assert cfg.actor.training_backend == "fsdp", (
            "algorithm.loss_type='embodied_art' currently requires actor.training_backend='fsdp'."
        )
        assert stage_num == 1, (
            "algorithm.loss_type='embodied_art' requires rollout.pipeline_stage_num=1."
        )
        art_updates = int(algorithm_cfg.get("art_updates_per_rollout", 2))
        assert art_updates in {1, 2} and algorithm_cfg.group_size % art_updates == 0, (
            "DiffusionART art_updates_per_rollout must be 1 or 2 and divide "
            "algorithm.group_size."
        )
        assert int(algorithm_cfg.get("update_epoch", 1)) == 1, (
            "DiffusionART requires algorithm.update_epoch=1."
        )
        assert cfg.runner.get("weight_sync_interval", 1) == 1, (
            "DiffusionART requires runner.weight_sync_interval=1."
        )
        assert cfg.env.train.group_size == algorithm_cfg.group_size, (
            "DiffusionART requires env.train.group_size to match algorithm.group_size."
        )
        decisions = 1
        if action_art:
            decisions = (
                cfg.env.train.max_steps_per_rollout_epoch // model_cfg.num_action_chunks
            )
        else:
            assert (
                cfg.env.train.max_steps_per_rollout_epoch == model_cfg.num_action_chunks
            ), (
                "Image/video DiffusionART requires one generated sample per rollout epoch."
            )
            assert algorithm_cfg.get("art_grouping", "index") == "index", (
                "algorithm.art_grouping='cluster' requires OpenPi; got "
                f"{algorithm_cfg.get('art_grouping')!r} for {model_type.value}."
            )
        expected_global_batch_size = (
            cfg.env.train.total_num_envs
            * cfg.env.train.rollout_epoch
            * decisions
            // art_updates
        )
        assert cfg.actor.global_batch_size == expected_global_batch_size, (
            "DiffusionART actor.global_batch_size must equal one disjoint update "
            f"window ({expected_global_batch_size})."
        )
        actor_world_size = component_placement.get_world_size("actor")
        shard_count = math.lcm(env_world_size, actor_world_size)
        if action_art:
            shard_count = math.lcm(
                shard_count, component_placement.get_world_size("rollout")
            )
        assert (
            cfg.env.train.total_num_envs % (shard_count * algorithm_cfg.group_size) == 0
        ), (
            "DiffusionART requires every actor trajectory shard to contain complete "
            "prompt groups."
        )
        timestep_fraction = float(algorithm_cfg.get("art_timestep_fraction", 1.0))
        assert 0 < timestep_fraction <= 1, (
            "algorithm.art_timestep_fraction must be in (0, 1]."
        )
        assert algorithm_cfg.get("art_loss_space", "velocity_linear_sigma") in {
            "velocity_linear_sigma",
            "velocity_uniform",
        }, "Unsupported algorithm.art_loss_space."
        assert algorithm_cfg.get("art_covariance_reduction", "unbiased") in {
            "unbiased",
            "population",
        }, "Unsupported algorithm.art_covariance_reduction."
        assert algorithm_cfg.get("art_direction_mode", "historical") in {
            "historical",
            "normalized_aggregate",
        }, "Unsupported algorithm.art_direction_mode."
        assert algorithm_cfg.get("art_scale_mode", "unit_normalized_covariance") in {
            "reward_mad",
            "raw_covariance",
            "reward_std_normalized_covariance",
            "unit_normalized_covariance",
        }, "Unsupported algorithm.art_scale_mode."
        assert algorithm_cfg.get("art_zero_signal_mode", "exact") == "exact", (
            "Scalar DiffusionART requires algorithm.art_zero_signal_mode='exact'."
        )
        supported_art_options = {
            "art_updates_per_rollout",
            "art_covariance_reduction",
            "art_direction_mode",
            "art_scale_mode",
            "art_guidance_gain",
            "art_zero_signal_mode",
            "art_zero_signal_atol",
            "art_loss_space",
            "art_mask_metric",
            "art_mask_threshold",
            "art_reference_noise_level",
            "art_corrective_mask_enabled",
            "art_exclude_final_step",
            "art_timestep_fraction",
            "art_reward_reduction",
            "art_eps",
            "art_grouping",
            "art_cluster_radius",
            "art_cluster_min_size",
        }
        unsupported_art_options = sorted(
            option
            for option in algorithm_cfg
            if option.startswith("art_") and option not in supported_art_options
        )
        assert not unsupported_art_options, (
            f"Unsupported DiffusionART options: {unsupported_art_options}."
        )
        assert algorithm_cfg.get("art_mask_metric", "sde_kl") in {
            "fixed_mse",
            "sde_kl",
        }, "Unsupported algorithm.art_mask_metric."
        for option, default in (
            ("art_mask_threshold", 1e-5),
            ("art_reference_noise_level", 0.8),
        ):
            value = algorithm_cfg.get(option, default)
            assert type(value) in (int, float) and math.isfinite(value) and value > 0, (
                f"algorithm.{option} must be a positive finite number."
            )
        assert type(algorithm_cfg.get("art_corrective_mask_enabled", True)) is bool, (
            "algorithm.art_corrective_mask_enabled must be boolean."
        )
        assert algorithm_cfg.get("art_reward_reduction", "mean") in {"mean", "sum"}, (
            "algorithm.art_reward_reduction must be 'mean' or 'sum'."
        )
        model_options = model_cfg.get(model_type.value)
        assert model_options.get("rl_mode") == "art", (
            f"actor.model.{model_type.value}.rl_mode must be 'art'."
        )
        if model_type == SupportedModel.SD3:
            assert (
                model_options.get("train_sampler") == "ode"
                and float(model_options.get("noise_level", 0.0)) == 0.0
            ), "SD3 DiffusionART requires deterministic ODE rollout."

    use_reward_model = cfg.get("reward", {}).get("use_reward_model", False)
    standalone_realworld = cfg.get("reward", {}).get("standalone_realworld", False)
    if use_reward_model and not standalone_realworld:
        assert stage_num == 1, (
            "use_reward_model requires rollout.pipeline_stage_num to be 1"
        )
        reward_worker_type = str(cfg.reward.get("worker_type", "model")).lower()
        assert reward_worker_type in {"model", "api"}, (
            "reward.worker_type must be either 'model' or 'api'."
        )
        reward_model_cfg = cfg.reward.get("model", {})
        if reward_worker_type == "api":
            assert reward_model_cfg.get("model_type") == "buffered_vlm", (
                "reward.worker_type='api' currently requires "
                "reward.model.model_type='buffered_vlm'."
            )
            api_cfg = cfg.reward.get("api", {})
            api_base = str(api_cfg.get("api_base") or "").strip()
            # Empty api_base means the trainer will call
            # launch_sglang_router_and_server with top-level router_server_args.
            if not api_base:
                assert "router_server_args" in cfg, (
                    "reward.worker_type='api' requires either reward.api.api_base or "
                    "the standard top-level router_server_args block for "
                    "Ray-managed SGLang."
                )
                assert "reward_server" in cfg.cluster.get("component_placement", {}), (
                    "Ray-managed SGLang reward API requires "
                    "cluster.component_placement.reward_server."
                )

    if cfg.runner.get("enable_decoupled_mode", False):
        assert stage_num == 1, (
            "enable_decoupled_mode requires rollout.pipeline_stage_num to be 1"
        )

    if enable_eval:
        assert cfg.env.get("eval", None) is not None, (
            "env.eval config is required when runner.val_check_interval > 0, "
            "runner.only_eval=True, or "
            "runner.task_type=embodied_eval."
        )
        eval_envs_per_stage = validate_eval_env_cfg(
            cfg, env_world_size, stage_num, model_cfg.num_action_chunks
        )
        for env_path, eval_env_cfg in EnvLayout.env_cfgs(
            cfg.env.eval, "env.eval"
        ).items():
            if not eval_env_cfg.early_stop_on_done:
                continue
            assert not eval_env_cfg.auto_reset, (
                f"{env_path}.early_stop_on_done requires {env_path}.auto_reset=false: "
                "each eval rollout epoch is one episode."
            )
            assert stage_num == 1, (
                f"{env_path}.early_stop_on_done requires rollout.pipeline_stage_num=1."
            )
            assert eval_envs_per_stage == 1, (
                f"{env_path}.early_stop_on_done requires one eval env per worker "
                f"(got {eval_envs_per_stage})."
            )
            assert component_placement.get_world_size("rollout") == env_world_size, (
                f"{env_path}.early_stop_on_done requires equal env and rollout "
                "worker counts."
            )
            assert not cfg.runner.get("enable_decoupled_mode", False), (
                f"{env_path}.early_stop_on_done does not support decoupled mode."
            )

    if not only_eval and algorithm_cfg.get("loss_type") != "embodied_refl":
        resolve_env_mode_cfg(cfg.env.train, "env.train", env_world_size)
        assert cfg.env.train.total_num_envs > 0, (
            "Total number of parallel environments for training must be greater than 0"
        )
        assert cfg.env.train.total_num_envs % env_world_size == 0, (
            "Total number of parallel environments for training must be divisible by the number of environment processes"
        )
        assert cfg.env.train.total_num_envs % env_world_size % stage_num == 0, (
            "Total number of parallel environments for training must be divisible by the number of environment processes and the number of pipeline stages"
        )
        assert cfg.env.train.total_num_envs // env_world_size // stage_num > 0, (
            "env.train.total_num_envs // env_world_size // rollout.pipeline_stage_num must be greater than 0"
        )
        train_layout = EnvLayout(cfg.env.train, env_world_size, "env.train")
        actor_world_size = component_placement.get_world_size("actor")
        if model_type == SupportedModel.LINGBOTVLAV2 and algorithm_cfg.get(
            "recompute_logprobs", False
        ):
            from rlinf.models.embodiment.lingbotvlav2.lingbotvlav2_config import (
                validate_batch_shape,
            )

            validate_batch_shape(
                cfg,
                train_layout,
                rollout_world_size=component_placement.get_world_size("rollout"),
                actor_world_size=actor_world_size,
                stage_num=stage_num,
            )
        train_envs_per_stage = (
            cfg.env.train.total_num_envs // env_world_size // stage_num
        )
        for env_path, train_env_cfg in EnvLayout.env_cfgs(
            cfg.env.train, "env.train"
        ).items():
            assert train_envs_per_stage % train_env_cfg.group_size == 0, (
                "env.train.total_num_envs // env_world_size // rollout.pipeline_stage_num "
                f"must be divisible by {env_path}.group_size"
            )
            assert (
                train_env_cfg.max_steps_per_rollout_epoch % model_cfg.num_action_chunks
                == 0
            ), (
                f"{env_path}.max_steps_per_rollout_epoch must be divisible by "
                f"actor.model.num_action_chunks ({model_cfg.num_action_chunks}), got "
                f"{train_env_cfg.max_steps_per_rollout_epoch}."
            )
        validate_env_training_cfg(
            cfg,
            train_layout,
            stage_num=stage_num,
            actor_world_size=actor_world_size,
        )
    with open_dict(cfg):
        weight_sync_interval = cfg.runner.get("weight_sync_interval", 1)
        assert weight_sync_interval > 0, "weight_sync_interval must be greater than 0"
        cfg.runner.weight_sync_interval = weight_sync_interval
        # Overlap environment bootstrap (reset) with actor training to hide reset latency.
        # This is enabled only when offload is disabled to avoid resource contention.
        # Note: If EnvWorker and Actor share the same accelerator, this may increase GPU memory
        # pressure during the overlap period.
        train_env_cfgs = EnvLayout.env_cfgs(cfg.env.get("train", None), "env.train")
        cfg.runner.overlap_env_bootstrap = bool(
            cfg.runner.get("overlap_env_bootstrap", False)
        ) and not any(
            env_cfg.get("enable_offload", False) for env_cfg in train_env_cfgs.values()
        )
        eval_env_cfgs = EnvLayout.env_cfgs(cfg.env.get("eval", None), "env.eval")
        from rlinf.envs import EnvRegistry

        env_root_dir = cfg.env.get("dir", None) or ".rlinf"
        train_mode_dir = (
            cfg.env.train.get("dir", None)
            if cfg.env.get("train", None) is not None
            else None
        )
        eval_mode_dir = (
            cfg.env.eval.get("dir", None)
            if cfg.env.get("eval", None) is not None
            else None
        )
        policy_setup = model_cfg.get("policy_setup", None)
        for env_path, env_cfg in {**train_env_cfgs, **eval_env_cfgs}.items():
            is_eval_env = env_path.startswith("env.eval")
            if is_eval_env and env_cfg.get("is_eval", None) is None:
                with open_dict(env_cfg):
                    env_cfg.is_eval = True
            mode_dir = eval_mode_dir if is_eval_env else train_mode_dir
            manifest = _get_env_manifest(
                EnvRegistry,
                env_cfg.env_type,
                env_dir=env_cfg.get("dir", None) or mode_dir or env_root_dir,
            )
            policy = EnvRegistry.get_config_policy(manifest.name)
            if not policy.supports_offload:
                assert not env_cfg.get("enable_offload", False), (
                    f"{env_path}.enable_offload must be false for {manifest.name}; "
                    "its simulator lifecycle does not support suspend/resume."
                )
            if policy.validate is not None:
                policy.validate(
                    env_cfg,
                    env_path=env_path,
                    mode="eval" if is_eval_env else "train",
                    policy_setup=policy_setup,
                    strict=True,
                )

    if model_type == SupportedModel.SUPERMIMIC:
        from rlinf.algorithms.supermimic.validate import (
            check_supermimic_placement,
            validate_supermimic_cfg,
        )

        validate_supermimic_cfg(cfg, only_eval=only_eval)
        if not only_eval:
            check_supermimic_placement(cfg, component_placement)
    validate_env_sandbox_cfg(cfg)
    validate_online_lerobot_env_cfg(cfg)
    validate_env_per_step_obs_cfg(cfg)
    validate_weight_sync_overlap_cfg(cfg)
    return cfg


def validate_env_sandbox_cfg(cfg: DictConfig) -> None:
    """Validate top-level ``sandboxes:`` plus env sandbox, endpoint, and compression settings."""
    from typing import get_args

    from rlinf.envs.process.config import ProcessConfig
    from rlinf.envs.sandbox import SandboxRegistry
    from rlinf.scheduler.transport.codec import CompressionCodec

    sandboxes = SandboxRegistry.parse_named_configs(cfg.get("sandboxes", None))
    env_root = cfg.get("env", None)
    if env_root is None:
        return
    valid_compressions = get_args(CompressionCodec)
    serving_keys = (
        "dir",
        "python",
        "process",
        "sandbox",
        "endpoint",
        "device",
        "idle_timeout_s",
        "warm_size",
        "warm_background",
        "warm_concurrency",
        "transport_compression",
    )
    blocks: list[tuple[str, Any]] = [("env", env_root)]
    for mode in ("train", "eval"):
        sub = env_root.get(mode, None)
        if sub is None:
            continue
        if EnvLayout.is_heterogeneous(sub):
            for key in serving_keys:
                if sub.get(key, None) is not None:
                    raise ValueError(
                        f"env.{mode} lists its envs under env.{mode}.{EnvLayout.ENVS_KEY}, "
                        f"so env.{mode}.{key} cannot be set at mode level; set it on each "
                        f"env under env.{mode}.{EnvLayout.ENVS_KEY} instead."
                    )
            for item_path, item in EnvLayout.env_cfgs(sub, f"env.{mode}").items():
                if isinstance(item, (dict, DictConfig)):
                    blocks.append((item_path, item))
        else:
            blocks.append((f"env.{mode}", sub))
    for path, block in blocks:
        EnvLayout.reject_removed_interpreter(block, path)
        python_exec = block.get("python", None)
        if python_exec is not None and (
            not isinstance(python_exec, str) or not python_exec.strip()
        ):
            raise ValueError(
                f"Expected non-empty string for {path}.python, got {python_exec!r}."
            )
        raw_process = block.get("process", None)
        if raw_process is not None:
            try:
                ProcessConfig.parse(raw_process, path=f"{path}.process")
            except TypeError as exc:
                raise ValueError(str(exc)) from exc
        SandboxRegistry.resolve_named_ref(
            block.get("sandbox", None), sandboxes, path=path
        )
        comp = block.get("transport_compression", None)
        if comp is not None and str(comp) not in valid_compressions:
            raise ValueError(
                f"Expected {path}.transport_compression in {valid_compressions}, got {comp!r}."
            )
        warm_size = block.get("warm_size", None)
        if warm_size is not None and (
            isinstance(warm_size, bool) or int(warm_size) < 0
        ):
            raise ValueError(f"Expected {path}.warm_size >= 0, got {warm_size!r}.")
        warm_background = block.get("warm_background", None)
        if warm_background is not None and not isinstance(warm_background, bool):
            raise ValueError(
                f"Expected bool for {path}.warm_background, got {warm_background!r}."
            )
        warm_concurrency = block.get("warm_concurrency", None)
        if warm_concurrency is not None and (
            isinstance(warm_concurrency, bool)
            or not isinstance(warm_concurrency, int)
            or warm_concurrency <= 0
        ):
            raise ValueError(
                f"Expected positive int for {path}.warm_concurrency, got {warm_concurrency!r}."
            )
        idle_timeout_s = block.get("idle_timeout_s", None)
        if idle_timeout_s is not None and (
            isinstance(idle_timeout_s, bool)
            or not isinstance(idle_timeout_s, (int, float))
            or not math.isfinite(idle_timeout_s)
            or idle_timeout_s <= 0
        ):
            raise ValueError(
                f"Expected finite positive number for {path}.idle_timeout_s, "
                f"got {idle_timeout_s!r}."
            )
        endpoint = block.get("endpoint", None)
        if endpoint is not None:
            if isinstance(endpoint, str):
                endpoints = [endpoint]
            elif isinstance(endpoint, (list, tuple, ListConfig)):
                endpoints = list(endpoint)
                if not endpoints:
                    raise ValueError(f"Expected non-empty list in {path}.endpoint.")
            else:
                raise ValueError(
                    f"Expected HTTP/HTTPS string or list in {path}.endpoint, got {endpoint!r}."
                )
            for ep in endpoints:
                ep_str = str(ep)
                if not (ep_str.startswith("http://") or ep_str.startswith("https://")):
                    raise ValueError(
                        f"Expected HTTP/HTTPS URL in {path}.endpoint, got {ep!r}."
                    )

    top_endpoint = env_root.get("endpoint", None)
    if top_endpoint is not None:
        train_sub = env_root.get("train", None)
        eval_sub = env_root.get("eval", None)
        runner_cfg = cfg.get("runner", None)
        eval_enabled = eval_sub is not None and (
            runner_cfg is None
            or runner_cfg.get("only_eval", False)
            or int(runner_cfg.get("val_check_interval", 0)) > 0
        )
        train_enabled = train_sub is not None and (
            runner_cfg is None or not runner_cfg.get("only_eval", False)
        )

        def _mode_has_explicit_endpoints(sub: Any, path: str) -> bool:
            env_cfgs = EnvLayout.env_cfgs(sub, path)
            return bool(env_cfgs) and all(
                isinstance(item, (dict, DictConfig))
                and item.get("endpoint", None) is not None
                for item in env_cfgs.values()
            )

        if (
            train_enabled
            and eval_enabled
            and (
                not _mode_has_explicit_endpoints(train_sub, "env.train")
                or not _mode_has_explicit_endpoints(eval_sub, "env.eval")
            )
        ):
            raise ValueError(
                "Top-level env.endpoint cannot be shared when both env.train and "
                "env.eval are enabled; set env.train.endpoint and/or env.eval.endpoint separately."
            )


def resolve_robot_control_mode(robot: str) -> str:
    """Derive ManiSkill ``control_mode`` from a model ``policy_setup`` string."""
    if robot == "panda-qpos":
        return "pd_joint_delta_pos"
    elif robot == "panda-ee-dpos":
        return "pd_ee_delta_pos"
    elif robot == "panda-ee-target-dpos":  # for GSEnv
        return "pd_ee_target_delta_pose"
    elif "google_robot_static" in robot:
        return "arm_pd_ee_delta_pose_align_interpolate_by_planner_gripper_pd_joint_target_delta_pos_interpolate_by_planner"
    elif "widowx" in robot:
        return "arm_pd_ee_target_delta_pose_align2_gripper_pd_joint_pos"
    elif "panda" in robot:
        return "pd_ee_body_target_delta_pose_real_root_frame"
    else:
        raise NotImplementedError(f"Robot {robot} not supported")


def _get_env_manifest(env_registry: Any, env_type: Any, *, env_dir: Any = None) -> Any:
    try:
        return env_registry.get(env_type, env_dir=env_dir)
    except KeyError as exc:
        raise ValueError(
            f"{env_type!r} is not a registered environment in EnvRegistry."
        ) from exc


def resolve_embodied_env_defaults(
    env_type: str,
    env_cfg: dict[str, Any],
    full_cfg: dict[str, Any],
    *,
    mode: str = "train",
    env_dir: Any = None,
) -> None:
    """Fill derived embodied env defaults from a full training YAML dict."""
    from rlinf.envs import EnvRegistry

    try:
        manifest = EnvRegistry.get(env_type, env_dir=env_dir)
    except KeyError:
        return
    if mode == "eval" and env_cfg.get("is_eval", None) is None:
        env_cfg["is_eval"] = True
    policy = EnvRegistry.get_config_policy(manifest.name)
    if policy.validate is None:
        return
    policy_setup = None
    for section in ("actor", "rollout"):
        model_block = (full_cfg.get(section) or {}).get("model")
        if isinstance(model_block, dict) and model_block.get("policy_setup"):
            policy_setup = str(model_block["policy_setup"])
            break
    policy.validate(
        env_cfg,
        env_path=f"env.{mode}",
        mode=mode,
        policy_setup=policy_setup,
        strict=False,
    )


def validate_openpi_art_cfg(cfg: DictConfig) -> None:
    """Validate grouped, finite-horizon LIBERO rollouts for OpenPi ART."""
    train = cfg.env.train
    model = cfg.actor.model
    options = model.openpi
    assert train.env_type == "libero", (
        "OpenPi ART currently requires env.train.env_type='libero'."
    )
    assert options.get("task", "rl") == "rl", "OpenPi ART requires openpi.task='rl'."
    assert options.get("rl_mode") == "art", "OpenPi ART requires openpi.rl_mode='art'."
    assert not options.get("is_nft", False), "OpenPi ART requires openpi.is_nft=False."
    assert (
        options.get("noise_method") == "flow_ode"
        and float(options.get("noise_level", 0)) == 0
    ), "OpenPi ART requires noise_method='flow_ode' and noise_level=0.0."
    assert not train.auto_reset and not train.ignore_terminations, (
        "OpenPi ART requires auto_reset=False and ignore_terminations=False for training."
    )
    assert train.get("use_fixed_reset_state_ids", False), (
        "OpenPi ART requires use_fixed_reset_state_ids=True to group identical initial states."
    )
    assert cfg.algorithm.group_size >= 2, (
        "OpenPi ART requires algorithm.group_size >= 2."
    )
    assert cfg.algorithm.get("art_reward_reduction", "sum") == "sum", (
        "OpenPi ART uses episode returns and requires art_reward_reduction='sum'."
    )
    grouping = cfg.algorithm.get("art_grouping", "index")
    assert grouping in {"index", "cluster"}, (
        "algorithm.art_grouping must be 'index' (natural_anchor) or 'cluster'."
    )
    assert train.rollout_epoch == 1, (
        "OpenPi ART treats each episode column as one trajectory; rollout_epoch must be 1."
    )
    if grouping == "cluster":
        supported_suites = {"libero_object", "libero_spatial", "libero_10"}
        assert train.task_suite_name in supported_suites, (
            "OpenPI ART cluster grouping requires task_suite_name in "
            f"{sorted(supported_suites)}, got {train.task_suite_name!r}."
        )
        radius = cfg.algorithm.get("art_cluster_radius", None)
        assert (
            isinstance(radius, (int, float))
            and not isinstance(radius, bool)
            and math.isfinite(radius)
            and radius > 0
        ), "algorithm.art_cluster_radius must be a positive finite number."
        minimum = cfg.algorithm.get("art_cluster_min_size", None)
        assert type(minimum) is int and 2 <= minimum <= cfg.algorithm.group_size, (
            "algorithm.art_cluster_min_size must be an integer between 2 and group_size."
        )
    action_chunk = options.get("action_chunk", model.num_action_chunks)
    assert action_chunk is None or int(action_chunk) == model.num_action_chunks, (
        "OpenPi ART requires openpi.action_chunk to match num_action_chunks."
    )
    action_dim = int(options.get("action_env_dim", model.action_dim))
    assert action_dim == model.action_dim and action_dim <= int(
        options.model_action_dim
    ), "OpenPi ART requires action_env_dim=action_dim <= model_action_dim."
    assert (
        train.max_steps_per_rollout_epoch > 0
        and train.max_steps_per_rollout_epoch % model.num_action_chunks == 0
    ), (
        "OpenPi ART requires max_steps_per_rollout_epoch to be a positive multiple of num_action_chunks."
    )
    assert train.max_steps_per_rollout_epoch >= train.max_episode_steps, (
        "OpenPi ART requires complete episodes: max_steps_per_rollout_epoch >= max_episode_steps."
    )
    assert not cfg.actor.get("enable_sft_co_train", False), (
        "OpenPi ART currently requires actor.enable_sft_co_train=False."
    )
    # Training starts from aligned reset groups; only cluster needs state features.
    with open_dict(cfg):
        train.art_grouping = grouping
        train.art_grouped_reset = True


def validate_offline_cfg(cfg: DictConfig) -> DictConfig:
    """Validation for offline tasks (e.g. IQL).

    Requires explicit offline IQL runtime fields and validates their ranges.
    """
    actor_global = cfg.actor.get("global_batch_size", None)
    actor_micro = cfg.actor.get("micro_batch_size", None)
    runner_local_update_steps = cfg.runner.get("local_update_steps", None)
    runner_max_steps = cfg.runner.get("max_steps", None)
    runner_only_eval = cfg.runner.get("only_eval", None)
    algorithm_gamma = cfg.algorithm.get("gamma", None)
    actor_seed = cfg.actor.get("seed", None)
    if actor_global is None:
        raise AssertionError("offline training requires actor.global_batch_size")
    if actor_micro is None:
        raise AssertionError("offline training requires actor.micro_batch_size")
    if runner_local_update_steps is None:
        raise AssertionError("offline training requires runner.local_update_steps")
    if runner_max_steps is None:
        raise AssertionError("offline training requires runner.max_steps")
    if runner_only_eval is None:
        raise AssertionError("offline training requires runner.only_eval")
    if algorithm_gamma is None:
        raise AssertionError("offline training requires algorithm.gamma")
    if actor_seed is None:
        raise AssertionError("offline training requires actor.seed")
    validate_env_sandbox_cfg(cfg)

    actor_global_int = int(actor_global)
    actor_micro_int = int(actor_micro)
    runner_local_update_steps_int = int(runner_local_update_steps)
    runner_max_steps_int = int(runner_max_steps)
    try:
        float(algorithm_gamma)
    except (TypeError, ValueError) as exc:
        raise AssertionError(
            f"algorithm.gamma must be numeric, got {algorithm_gamma!r}"
        ) from exc
    try:
        int(actor_seed)
    except (TypeError, ValueError) as exc:
        raise AssertionError(
            f"actor.seed must be int-castable, got {actor_seed!r}"
        ) from exc

    assert actor_global_int > 0, (
        f"actor.global_batch_size must be > 0, got {actor_global_int}"
    )
    assert actor_micro_int > 0, (
        f"actor.micro_batch_size must be > 0, got {actor_micro_int}"
    )
    assert runner_local_update_steps_int > 0, (
        "runner.local_update_steps must be > 0 for offline training"
    )
    assert runner_max_steps_int >= 0, (
        f"runner.max_steps must be >= 0, got {runner_max_steps_int}"
    )
    assert actor_global_int >= actor_micro_int, (
        "actor.global_batch_size must be >= actor.micro_batch_size for offline training"
    )

    with open_dict(cfg):
        cfg.runner.only_eval = bool(runner_only_eval)
    _inherit_rollout_model_path(cfg.get("rollout", None), cfg.get("actor", None))
    if _parse_rollout_match_actor_precision(cfg):
        raw_model_type = OmegaConf.select(
            cfg,
            "rollout.model.model_type"
            if cfg.runner.only_eval
            else "actor.model.model_type",
            default=None,
        )
        if raw_model_type is None:
            raw_model_type = OmegaConf.select(
                cfg, "actor.model.model_type", default=None
            )
        if raw_model_type is None:
            model_type: Optional[SupportedModel | str] = None
        else:
            try:
                model_type = SupportedModel(raw_model_type)
            except NotImplementedError:
                model_type = raw_model_type
        _validate_rollout_precision_cfg(cfg, model_type, cfg.runner.only_eval)

    if cfg.runner.val_check_interval > 0 or cfg.runner.only_eval:
        component_placement = HybridComponentPlacement(cfg, Cluster())
        stage_num = cfg.rollout.pipeline_stage_num
        env_world_size = component_placement.get_world_size("env")
        validate_eval_env_cfg(
            cfg, env_world_size, stage_num, cfg.actor.model.num_action_chunks
        )
    return cfg


def validate_sft_cfg(cfg: DictConfig) -> DictConfig:
    assert cfg.actor.get("global_batch_size", None) is not None, (
        "the actor.global_batch_size is not set"
    )
    assert cfg.actor.get("micro_batch_size", None) is not None, (
        "the actor.micro_batch_size is not set"
    )

    with open_dict(cfg):
        if cfg.data.get("train_data_paths", None) is None:
            # if train_data_paths is None, the code will just eval the model
            assert cfg.data.get("val_data_paths", None) is not None, (
                "the data.train_data_paths is None, so data.val_data_paths is required"
            )
        elif cfg.data.get("val_data_paths", None) is not None:
            # set the val_check_interval to max_epochs
            if cfg.runner.get("val_check_interval", None) is None:
                cfg.runner.val_check_interval = cfg.runner.max_epochs
        else:
            # set the val_check_interval to -1 if there is no eval data or is not set
            cfg.runner.val_check_interval = cfg.runner.get("val_check_interval", -1)

        model_type = cfg.actor.model.get("model_type", None)
        if SupportedModel(model_type) == SupportedModel.OPENPI:
            openpi_cfg = cfg.actor.model.openpi
            history_cfg = cfg.data.get("short_memory")
            if openpi_cfg.get("short_memory", False):
                assert history_cfg is not None, (
                    "actor.model.openpi.short_memory=True requires data.short_memory; "
                    "got no history sampling configuration."
                )
            if history_cfg is not None:
                assert not openpi_cfg.get("use_rlt", False), (
                    "OpenPI use_rlt=True requires the RLT loader; "
                    "got short_memory enabled in the model or data configuration."
                )
        elif SupportedModel(model_type) == SupportedModel.DREAMZERO:
            from rlinf.models.embodiment.dreamzero.dreamzero_config import (
                validate_dreamzero_sft_model_cfg,
            )

            cfg.actor.model = validate_dreamzero_sft_model_cfg(cfg.actor.model)

        elif SupportedModel(model_type) == SupportedModel.COSMOS3:
            from rlinf.models.embodiment.cosmos3.cosmos3_config import (
                validate_cosmos3_sft_model_cfg,
            )

            cfg.actor.model = validate_cosmos3_sft_model_cfg(cfg.actor.model)
        elif SupportedModel(model_type) == SupportedModel.LINGBOTVLAV2:
            from rlinf.models.embodiment.lingbotvlav2.utils import (
                validate_lingbotvlav2_sft_cfg,
            )

            validate_lingbotvlav2_sft_cfg(cfg)

        _validate_steam_ensemble_cfg(cfg.actor)

    return cfg


def _validate_steam_ensemble_cfg(actor_cfg: DictConfig) -> None:
    """Validate STEAM ensemble-specific settings."""
    model_cfg = actor_cfg.get("model", None)
    if model_cfg is None or model_cfg.get("model_type", None) != "steam_value_model":
        return

    # Import lazily to avoid a circular dependency:
    # rlinf.config -> rlinf.models.embodiment... -> rlinf.models -> rlinf.config
    from rlinf.models.embodiment.value_model.steam.configuration import (
        validate_steam_ensemble_settings,
    )

    try:
        ensemble_size = validate_steam_ensemble_settings(
            ensemble_size=model_cfg.get("ensemble_size", 1),
            micro_batch_size=actor_cfg.micro_batch_size,
            global_batch_size=actor_cfg.global_batch_size,
        )
    except ValueError as exc:
        raise AssertionError(str(exc)) from exc

    with open_dict(model_cfg):
        model_cfg.ensemble_size = ensemble_size


def _is_ma_fsdp_reinforce(cfg: DictConfig) -> bool:
    """Return True when ``cfg`` uses MAFSDPActor with REINFORCE policy loss."""
    loss_type = OmegaConf.select(cfg, "algorithm.loss_type", default=None)
    return (
        isinstance(loss_type, str)
        and loss_type.lower() == "reinforce"
        and OmegaConf.select(cfg, "actor.training_backend", default=None) == "fsdp"
        and bool(
            OmegaConf.select(cfg, "agentloop.is_dynamic_rollout_batch", default=False)
        )
    )


def _ensure_searchr1_ppo_sglang_server_default(cfg: DictConfig) -> None:
    """Default ``rollout.sglang.backend_type`` to ``'server'`` for sync SearchR1 PPO."""
    if (
        OmegaConf.select(cfg, "reward.reward_type", default=None) != "searchr1"
        or not OmegaConf.select(cfg, "critic.use_critic_model", default=False)
        or not OmegaConf.select(cfg, "runner.synchronous", default=False)
        or OmegaConf.select(cfg, "actor.training_backend", default=None) != "megatron"
        or OmegaConf.select(cfg, "critic.training_backend", default=None) != "megatron"
        or OmegaConf.select(cfg, "rollout.rollout_backend", default="sglang")
        != "sglang"
    ):
        return
    with open_dict(cfg.rollout):
        if cfg.rollout.get("sglang", None) is None:
            cfg.rollout.sglang = {}
        cfg.rollout.sglang.setdefault("backend_type", "server")


def _component_physical_devices(
    component_placement: ComponentPlacement,
    cluster: Cluster,
    component_name: str,
) -> set[tuple[int, int]]:
    """Return ``(cluster_node_rank, local_hardware_rank)`` pairs for a component."""
    placements = component_placement.get_strategy(component_name).get_placement(cluster)
    return {
        (placement.cluster_node_rank, hw_rank)
        for placement in placements
        for hw_rank in placement.local_hardware_ranks
    }


def _validate_sglang_offload_speculative_cfg(cfg: DictConfig) -> None:
    """Reject disabling draft CPU backup when placement offloads SGLang rollout."""
    rollout_cfg = cfg.get("rollout", None)
    if (
        rollout_cfg is None
        or rollout_cfg.get("rollout_backend", "sglang") != "sglang"
        or rollout_cfg.get("sglang", None) is None
    ):
        return

    from rlinf.workers.rollout.sglang.server_args import (
        needs_offload_draft_backup_check,
        validate_sglang_offload_speculative_config,
    )

    enforce_eager = bool(rollout_cfg.get("enforce_eager", False))
    sync_mtp = bool(rollout_cfg.get("sync_mtp", False))
    if not needs_offload_draft_backup_check(
        rollout_cfg.sglang,
        enforce_eager=enforce_eager,
        sync_mtp=sync_mtp,
    ):
        return

    cluster = Cluster()
    component_placement = ComponentPlacement(cfg, cluster)
    is_auto = (
        bool(OmegaConf.select(cfg, "cluster.auto_scheduler", default=False))
        and "critic" not in component_placement.components
    )
    will_offload = is_auto
    if (
        not will_offload
        and "actor" in component_placement.components
        and "rollout" in component_placement.components
    ):
        actor_devices = _component_physical_devices(
            component_placement, cluster, "actor"
        )
        rollout_devices = _component_physical_devices(
            component_placement, cluster, "rollout"
        )
        will_offload = not actor_devices.isdisjoint(rollout_devices)

    validate_sglang_offload_speculative_config(
        rollout_cfg.sglang,
        enforce_eager=enforce_eager,
        sync_mtp=sync_mtp,
        will_offload=will_offload,
    )


def validate_reasoning_cfg(cfg: DictConfig) -> DictConfig:
    assert (
        _is_ma_fsdp_reinforce(cfg)
        or cfg.algorithm.recompute_logprobs
        or cfg.rollout.return_logprobs
    ), (
        "One of `algorithm.recompute_logprobs` or `rollout.return_logprobs` must be True to compute `prev_logprobs`."
    )

    with open_dict(cfg):
        cfg.algorithm.training_batch_size_per_gpu = cfg.algorithm.get(
            "training_batch_size_per_gpu", 1
        )
        cfg.algorithm.n_minibatches = cfg.algorithm.get("n_minibatches", 1)
        cfg.algorithm.max_num_gen_batches = cfg.algorithm.get("max_num_gen_batches", 1)
        cfg.actor.micro_batch_size = cfg.algorithm.training_batch_size_per_gpu
        cfg.actor.global_batch_size = (
            cfg.data.rollout_batch_size
            * cfg.algorithm.group_size
            // cfg.algorithm.n_minibatches
        )
        assert cfg.actor.micro_batch_size >= 1
        assert cfg.actor.global_batch_size >= 1
        if hasattr(cfg, "critic"):
            cfg.critic.micro_batch_size = cfg.algorithm.training_batch_size_per_gpu
            cfg.critic.global_batch_size = (
                cfg.data.rollout_batch_size
                * cfg.algorithm.group_size
                // cfg.algorithm.n_minibatches
            )
        assert cfg.runner.seq_length > cfg.data.max_prompt_length, (
            f"runner.seq_length ({cfg.runner.seq_length}) must be greater than data.max_prompt_length ({cfg.data.max_prompt_length})"
        )

        # add configs for importance sampling fix
        cfg.algorithm.recompute_logprobs = (
            cfg.algorithm.recompute_logprobs
            or cfg.algorithm.get("importance_sampling_fix", False)
        )
        _validate_importance_sampling_cfg(
            cfg.algorithm,
            is_dynamic_rollout_batch=bool(
                OmegaConf.select(
                    cfg, "agentloop.is_dynamic_rollout_batch", default=False
                )
            ),
        )
        _validate_ppo_clip_cfg(cfg.algorithm)

        _ensure_searchr1_ppo_sglang_server_default(cfg)
        cfg.rollout = validate_rollout_cfg(
            cfg.rollout,
            cfg.algorithm,
            cfg.get("actor", None),
        )
    return cfg


def _load_advantage_specs():
    """Ensure built-in and ``RLINF_EXT_MODULE`` advantage specs are registered."""
    # Imported lazily to avoid circular imports through rlinf.algorithms ->
    # rlinf.agents -> rlinf.models -> rlinf.config.
    import rlinf.algorithms.advantages  # noqa: F401
    from rlinf.algorithms.registry import ADV_REGISTRY, get_advantage_spec

    load_user_extension_module()
    return {name: get_advantage_spec(name) for name in ADV_REGISTRY}


def _validate_agentic_tokenizer_cfg(cfg: DictConfig) -> None:
    """Validate that agentloop.agentic_tokenizer matches rollout.sglang.tool_call_parser."""
    agentic_tokenizer = OmegaConf.select(
        cfg, "agentloop.agentic_tokenizer", default=None
    )
    if agentic_tokenizer is None or agentic_tokenizer == "default":
        return
    # Imported lazily: a top-level import would be circular, since
    # rlinf.agents imports rlinf.models, which imports rlinf.config.
    from rlinf.agents.tokenization.agentic_tokenizer import (
        agentic_tokenizer_tool_call_parser,
    )

    expected_parser = agentic_tokenizer_tool_call_parser(agentic_tokenizer)
    actual_parser = OmegaConf.select(
        cfg, "rollout.sglang.tool_call_parser", default=None
    )
    if expected_parser is not None and actual_parser != expected_parser:
        raise ValueError(
            f"agentloop.agentic_tokenizer={agentic_tokenizer!r} binds "
            f"tool_call_parser={expected_parser!r}, but "
            f"rollout.sglang.tool_call_parser={actual_parser!r}."
        )


def validate_searchr1_cfg(cfg: DictConfig) -> DictConfig:
    """Validate SearchR1 multi-agent training requirements before launch."""
    if OmegaConf.select(cfg, "agentloop.is_dynamic_rollout_batch", default=False):
        use_critic = bool(
            OmegaConf.select(cfg, "critic.use_critic_model", default=False)
        )
        adv_specs = _load_advantage_specs()
        adv_type = cfg.algorithm.adv_type
        spec = adv_specs.get(adv_type.lower()) if isinstance(adv_type, str) else None
        if spec is None or not spec.dynamic or spec.requires_critic != use_critic:
            expected = sorted(
                name
                for name, candidate in adv_specs.items()
                if candidate.dynamic and candidate.requires_critic == use_critic
            )
            raise ValueError(
                f"Multi-turn training with critic.use_critic_model={use_critic} "
                f"requires a dynamic advantage estimator in {expected}, "
                f"got {adv_type!r}."
            )
        if cfg.algorithm.get("importance_sampling_fix", False):
            raise ValueError(
                "Dynamic rollout batch multi-agent actors do not support "
                "algorithm.importance_sampling_fix=True."
            )
    _validate_agentic_tokenizer_cfg(cfg)
    reward_cfg = cfg.get("reward", None)
    if reward_cfg is None or reward_cfg.get("reward_type", None) != "searchr1":
        return cfg

    with open_dict(cfg.agentloop):
        cfg.agentloop.setdefault("truncate_response", True)
    if not cfg.agentloop.get("is_dynamic_rollout_batch", False):
        raise ValueError("SearchR1 requires agentloop.is_dynamic_rollout_batch=True.")
    recompute = bool(cfg.algorithm.recompute_logprobs)
    return_lp = bool(cfg.rollout.get("return_logprobs", False))
    allow_no_logprobs = _is_ma_fsdp_reinforce(cfg) and not recompute and not return_lp
    if not allow_no_logprobs and return_lp != (not recompute):
        raise ValueError(
            "SearchR1 requires rollout.return_logprobs == "
            "not algorithm.recompute_logprobs "
            f"(algorithm.recompute_logprobs={cfg.algorithm.recompute_logprobs}, "
            f"rollout.return_logprobs={cfg.rollout.get('return_logprobs', False)}). "
            "The agent loop slices the rollout logprobs returned by the engine; "
            "set rollout.return_logprobs: ${not:${algorithm.recompute_logprobs}}."
        )
    if cfg.data.get("apply_chat_template_kwargs", {}) and not cfg.data.get(
        "apply_chat_template", False
    ):
        raise ValueError(
            "data.apply_chat_template_kwargs is set but "
            "data.apply_chat_template is False: the kwargs only reach the chat "
            "template through dataset prompt rendering. Set "
            "data.apply_chat_template: True or remove the kwargs."
        )

    if cfg.critic.get("use_critic_model", False):
        if not cfg.runner.get("synchronous", False):
            raise ValueError("SearchR1 PPO requires runner.synchronous=True.")
        if (
            cfg.actor.training_backend != "megatron"
            or cfg.critic.training_backend != "megatron"
            or cfg.rollout.rollout_backend != "sglang"
        ):
            raise ValueError(
                "SearchR1 PPO requires Megatron actor/critic and SGLang rollout."
            )
        _ensure_searchr1_ppo_sglang_server_default(cfg)
        if cfg.algorithm.kl_beta != 0 or cfg.algorithm.get("reinpp_kl_beta", 0) != 0:
            raise ValueError("SearchR1 PPO requires zero KL reward/loss coefficients.")
        if cfg.algorithm.group_size != 1:
            raise ValueError("SearchR1 PPO requires algorithm.group_size=1.")
        if cfg.algorithm.get("loss_agg_func", "token-mean") != "token-mean":
            raise ValueError(
                "SearchR1 PPO requires algorithm.loss_agg_func=token-mean."
            )
        if not cfg.algorithm.get("use_valid_token_scale", False):
            raise ValueError(
                "SearchR1 PPO requires algorithm.use_valid_token_scale=True."
            )
        if cfg.algorithm.get("loss_scales", []):
            raise ValueError("SearchR1 PPO requires uniform action-token loss weights.")
        for role in ("actor", "critic"):
            if (
                cfg[role].model.tensor_model_parallel_size != 1
                or cfg[role].model.pipeline_model_parallel_size != 1
                or cfg[role].model.get("context_parallel_size", 1) != 1
            ):
                raise ValueError(
                    "Synchronous SearchR1 PPO currently requires TP=PP=CP=1."
                )
        if cfg.algorithm.get("importance_sampling_fix", False):
            raise ValueError(
                "Synchronous SearchR1 PPO uses a fixed old policy without importance_sampling_fix."
            )

    component_placement = ModelParallelComponentPlacement(cfg, Cluster())
    if cfg.critic.get("use_critic_model", False) and (
        not component_placement.is_collocated
        or component_placement.get_hardware_ranks("critic")
        != component_placement.get_hardware_ranks("actor")
    ):
        raise ValueError(
            "Synchronous SearchR1 PPO requires actor, critic, and rollout "
            "to share the same GPUs."
        )
    if not component_placement.is_collocated:
        # Both the Megatron and FSDP multi-agent actors gather the full
        # rollout batch before training, so they also run under disaggregated
        # placement.
        if cfg.actor.training_backend not in ("megatron", "fsdp"):
            raise ValueError(
                "SearchR1 multi-agent actors support only collocated component "
                "placement unless actor.training_backend is 'megatron' or 'fsdp', "
                f"found {cfg.actor.training_backend!r}."
            )
    return cfg


def validate_async_agent_cfg(cfg: DictConfig) -> DictConfig:
    """Validate generic async agentic training settings and fill rollout_buffer defaults."""
    if not cfg.runner.get("async_mode", False):
        return cfg
    if (
        cfg.runner.get("task_type", None) != "reasoning"
        and cfg.get("agentloop", None) is None
    ):
        return cfg

    training_backend = OmegaConf.select(cfg, "actor.training_backend", default=None)
    if training_backend is not None and training_backend not in ("megatron", "fsdp"):
        raise ValueError(
            "Async agent training supports only actor.training_backend "
            f"'megatron' or 'fsdp', found {training_backend!r}."
        )
    if training_backend == "fsdp" and OmegaConf.select(
        cfg, "algorithm.importance_sampling_fix", default=False
    ):
        raise ValueError(
            "Async agent training with the FSDP multi-agent actor does not "
            "support algorithm.importance_sampling_fix=True."
        )

    component_placement = ModelParallelComponentPlacement(cfg, Cluster())
    if not component_placement.is_disaggregated:
        raise ValueError(
            "Async agent training requires the actor and the rollout "
            "to be deployed on separate GPUs (disaggregated placement); "
            "the current placement mode is "
            f"{component_placement.placement_mode.name}."
        )
    # Deliberately no setdefault for backend_type: this runs after
    # validate_sglang_cfg, and filling a default here would bypass its
    # mutual-exclusion check between serving_mode and the server backend.
    rollout_backend = cfg.rollout.get("rollout_backend", None)
    backend_type = OmegaConf.select(
        cfg, "rollout.sglang.backend_type", default="engine"
    )
    if rollout_backend != "sglang" or backend_type != "server":
        raise ValueError(
            "Async agent training requires "
            "rollout.rollout_backend: sglang with "
            "rollout.sglang.backend_type: server: the weight sync "
            "pauses and resumes generation through the SGLang server "
            f"HTTP interface. Found rollout.rollout_backend="
            f"{rollout_backend!r} and rollout.sglang.backend_type="
            f"{backend_type!r}."
        )
    if cfg.algorithm.get("staleness_threshold", None) is not None:
        raise ValueError(
            f"algorithm.staleness_threshold is the embodied async "
            f"runner's admission setting and is not used by async agent "
            f"training (found {cfg.algorithm.staleness_threshold}). "
            "Admission is controlled by rollout_buffer."
            "max_inflight_groups and rollout_buffer.max_buffered_groups; "
            "how stale training data may be is bounded by "
            "rollout_buffer.max_buffered_groups and agentloop."
            "max_actor_accept_staleness. Remove the field."
        )
    task_name = OmegaConf.select(cfg, "agentloop.task_name", default=None)
    if task_name is None:
        raise ValueError(
            "agentloop.task_name is required in async training: it keys "
            "the rollout buffer's per-task state and is stamped on "
            "every rollout request. Set it to the agent task's name "
            "(e.g. 'searchr1')."
        )
    max_actor_accept_staleness = OmegaConf.select(
        cfg, "agentloop.max_actor_accept_staleness", default=None
    )
    if max_actor_accept_staleness is not None and (max_actor_accept_staleness < 0):
        raise ValueError(
            f"agentloop.max_actor_accept_staleness must be >= 0, found "
            f"{max_actor_accept_staleness}: a negative value would drop "
            "every group as stale."
        )
    # Defaults are set here once; the async runner and the rollout
    # buffer read the fields without further fallbacks.
    with open_dict(cfg):
        if cfg.rollout.get("pause_mode", None) is None:
            cfg.rollout.pause_mode = "retract"
        rollout_batch_size = cfg.data.get("rollout_batch_size", None)
        max_running_requests = cfg.rollout.get("max_running_requests", None)
        if cfg.get("rollout_buffer", None) is None:
            cfg.rollout_buffer = {}
        if cfg.rollout_buffer.get("max_dropped_groups_per_step", None) is None:
            if rollout_batch_size is not None:
                cfg.rollout_buffer.max_dropped_groups_per_step = 10 * rollout_batch_size
        if cfg.rollout_buffer.get("max_inflight_groups", None) is None:
            if rollout_batch_size is not None and max_running_requests is not None:
                group_size = cfg.algorithm.group_size
                num_instances = component_placement.rollout_num_model_instances
                # In-flight groups' trajectories run at about 1.2x the
                # engine capacity: the margin covers in-flight groups
                # whose trajectories are waiting on tools or on the
                # group's slowest member.
                cfg.rollout_buffer.max_inflight_groups = math.ceil(
                    max_running_requests * num_instances * 1.2 / group_size
                )
        if cfg.rollout_buffer.get("max_buffered_groups", None) is None:
            if rollout_batch_size is not None:
                cfg.rollout_buffer.max_buffered_groups = 2 * rollout_batch_size
    if cfg.rollout_buffer.get("max_inflight_groups", None) is None:
        raise ValueError(
            "rollout_buffer.max_inflight_groups is not set and cannot "
            "be derived: async training derives it from "
            "rollout.max_running_requests. Set rollout."
            "max_running_requests or rollout_buffer.max_inflight_groups."
        )
    if cfg.rollout_buffer.max_inflight_groups < 1:
        raise ValueError(
            f"rollout_buffer.max_inflight_groups must be >= 1, found "
            f"{cfg.rollout_buffer.max_inflight_groups}."
        )
    rollout_batch_size = cfg.data.get("rollout_batch_size", None)
    if rollout_batch_size is not None and (
        cfg.rollout_buffer.max_buffered_groups < rollout_batch_size
    ):
        raise ValueError(
            f"rollout_buffer.max_buffered_groups "
            f"({cfg.rollout_buffer.max_buffered_groups}) must be >= "
            f"data.rollout_batch_size ({rollout_batch_size}): a smaller "
            "buffer can never hold a full training batch."
        )
    if cfg.rollout_buffer.max_dropped_groups_per_step < 1:
        raise ValueError(
            f"rollout_buffer.max_dropped_groups_per_step must be >= 1, "
            f"found {cfg.rollout_buffer.max_dropped_groups_per_step}."
        )
    if (
        max_actor_accept_staleness is not None
        and rollout_batch_size is not None
        and max_actor_accept_staleness
        < math.ceil(cfg.rollout_buffer.max_buffered_groups / rollout_batch_size)
    ):
        # When the actor is the bottleneck, the oldest buffered group
        # has waited about max_buffered_groups / rollout_batch_size
        # steps; a stricter staleness cap would systematically drop it
        # and waste the generate compute behind it.
        logging.warning(
            f"agentloop.max_actor_accept_staleness "
            f"({max_actor_accept_staleness}) is below the buffer's "
            f"depth in steps (rollout_buffer.max_buffered_groups "
            f"{cfg.rollout_buffer.max_buffered_groups} / "
            f"data.rollout_batch_size {rollout_batch_size}). When "
            "training is the bottleneck, the oldest buffered groups "
            "have waited about that many steps and will be dropped "
            "as stale, wasting the generate compute behind them; the "
            "actor only waits for new groups when so many are dropped "
            "that the buffer cannot fill a batch. Raise "
            "max_actor_accept_staleness or lower max_buffered_groups."
        )
    down_sampling_cfg = cfg.algorithm.get("down_sampling", None) or {}
    if down_sampling_cfg.get("do_down_sampling", False):
        down_sampling_config = down_sampling_cfg.get("down_sampling_config", None) or {}
        if not down_sampling_config.get("reject_equal_reward", False):
            raise ValueError(
                "Async runs support only reject_equal_reward under "
                "algorithm.down_sampling.down_sampling_config: group "
                "filtering runs in the RolloutBufferWorker and "
                "within-group down sampling is not implemented there."
            )
        unsupported = {
            key: value
            for key, value in down_sampling_config.items()
            if key != "reject_equal_reward" and value
        }
        if unsupported:
            raise ValueError(
                f"Async runs support only reject_equal_reward under "
                f"algorithm.down_sampling.down_sampling_config; found "
                f"enabled options {sorted(unsupported.keys())}. Group "
                "filtering runs in the RolloutBufferWorker and "
                "within-group down sampling is not implemented there."
            )
        if cfg.runner.get("max_steps", -1) < 0:
            raise ValueError(
                "algorithm.down_sampling.down_sampling_config."
                "reject_equal_reward requires an explicit "
                "runner.max_steps: dropped groups consume prompts "
                "faster than steps, so the epoch-derived step count "
                "is wrong."
            )
    if cfg.rollout.pause_mode not in ("in_place", "retract", "drain"):
        raise ValueError(
            f"rollout.pause_mode must be one of in_place/retract/drain, "
            f"found {cfg.rollout.pause_mode!r}."
        )
    if cfg.data.get("rollout_batch_size", None) is not None:
        actor_dp_size = component_placement.actor_dp_size
        if cfg.data.rollout_batch_size % actor_dp_size != 0:
            raise ValueError(
                f"data.rollout_batch_size ({cfg.data.rollout_batch_size}) "
                f"must be divisible by the actor data-parallel size "
                f"({actor_dp_size}): each DP rank takes "
                f"rollout_batch_size // {actor_dp_size} groups per step, "
                "and a remainder would leave groups behind in "
                "rollout_channel to be picked up by the next step."
            )
    if cfg.rollout.pause_mode == "in_place":
        logging.warning(
            "rollout.pause_mode=in_place keeps the prefix cache across "
            "weight syncs, so later requests reuse prefix KV computed "
            "with older weights; this staleness is not reflected in "
            "version_start/version_end. retract is recommended for "
            "training."
        )
    return cfg


AGENTIC_SESSION_TASK_TYPES = ("reasoning", "coding_online_rl")
EMBODIED_SESSION_TASK_TYPES = ("embodied", "embodied_eval")

_SESSION_SERVER_TASK_DEFAULTS: dict[str, dict[str, Any]] = {
    "agentic": {"transport": "http", "num_servers": 1},
    "embodied": {"transport": "channel", "num_servers": None},
}


def resolve_session_task_type(
    cfg: DictConfig, *, allow_unknown: bool = False
) -> Optional[str]:
    """Resolve the session server task family from ``cfg``.

    Args:
        cfg: Full RLinf config.
        allow_unknown: When ``True``, return ``None`` instead of raising for
            configs whose task type does not use the session server.

    Raises:
        ValueError: If ``allow_unknown`` is ``False`` and neither
            ``runner.task_type`` nor ``rollout.sglang.serving_mode`` matches a
            supported session server task family.
    """
    raw_task_type = str(OmegaConf.select(cfg, "runner.task_type", default="") or "")
    serving_mode = str(
        OmegaConf.select(cfg, "rollout.sglang.serving_mode", default="") or ""
    )
    if raw_task_type in AGENTIC_SESSION_TASK_TYPES:
        return "agentic"
    elif raw_task_type in EMBODIED_SESSION_TASK_TYPES or serving_mode == "embodied":
        return "embodied"
    elif allow_unknown:
        return None
    else:
        raise ValueError(
            "Unsupported session server task_type: "
            f"runner.task_type={raw_task_type!r}, "
            f"rollout.sglang.serving_mode={serving_mode!r}. "
            f"Expected runner.task_type in "
            f"{AGENTIC_SESSION_TASK_TYPES + EMBODIED_SESSION_TASK_TYPES}."
        )


def _coerce_cfg_int(section: DictConfig, key: str, default: int, *, path: str) -> int:
    raw = section.get(key, None)
    if raw is None:
        return default
    if isinstance(raw, bool):
        raise ValueError(f"{path}.{key} must be an integer, found {raw!r}.")
    if isinstance(raw, float):
        if not math.isfinite(raw) or not raw.is_integer():
            raise ValueError(f"{path}.{key} must be an integer, found {raw!r}.")
        return int(raw)
    try:
        return int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{path}.{key} must be an integer, found {raw!r}.") from exc


def _coerce_cfg_float(
    section: DictConfig, key: str, default: float, *, path: str
) -> float:
    raw = section.get(key, None)
    if raw is None:
        return default
    if isinstance(raw, bool):
        raise ValueError(f"{path}.{key} must be a number, found {raw!r}.")
    try:
        return float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{path}.{key} must be a number, found {raw!r}.") from exc


def _validate_embodied_session_server_cfg(cfg: DictConfig, *, only_eval: bool) -> None:
    if bool(OmegaConf.select(cfg, "runner.enable_decoupled_mode", default=False)):
        raise ValueError(
            "Embodied SGLang rollout requires runner.enable_decoupled_mode=False, "
            "found True."
        )
    if cfg.session_server.transport != "channel":
        raise ValueError(
            "session_server.enable requires session_server.transport "
            f"'channel' for embodied tasks, found {cfg.session_server.transport!r}."
        )
    if not only_eval and cfg.session_server.http_max_retries != 0:
        raise ValueError(
            "Embodied SGLang training requires session_server.http_max_retries=0, "
            f"found {cfg.session_server.http_max_retries!r}."
        )
    if cfg.session_server.topk_log_probs > 0:
        raise ValueError(
            "session_server.topk_log_probs is only supported for agentic "
            f"session server tasks, found {cfg.session_server.topk_log_probs!r}."
        )
    with open_dict(cfg):
        if cfg.rollout.get("router", None) is None:
            cfg.rollout.router = {}
        router_cfg = cfg.rollout.router
        router_cfg.enable = bool(router_cfg.get("enable", False))
        if router_cfg.enable:
            router_cfg.type = router_cfg.get("type", None) or "sglang"
            router_cfg.group_name = (
                router_cfg.get("group_name", None) or "SGLangRouterGroup"
            )
            router_cfg.node_group = router_cfg.get("node_group", None)
            router_cfg.policy = router_cfg.get("policy", None) or "round_robin"
            router_cfg.disable_retries = bool(
                True
                if router_cfg.get("disable_retries", None) is None
                else router_cfg.get("disable_retries")
            )
            router_cfg.disable_health_check = bool(
                True
                if router_cfg.get("disable_health_check", None) is None
                else router_cfg.get("disable_health_check")
            )
            router_cfg.request_timeout_secs = _coerce_cfg_int(
                router_cfg,
                "request_timeout_secs",
                max(600, math.ceil(cfg.session_server.generate_timeout_s)),
                path="rollout.router",
            )
            router_cfg.log_level = router_cfg.get("log_level", None) or "warn"

    if cfg.rollout.router.enable:
        if cfg.rollout.router.type != "sglang":
            raise ValueError(
                f"rollout.router.type must be 'sglang' when "
                f"rollout.router.enable is true, found {cfg.rollout.router.type!r}."
            )
        allowed_policies = ("round_robin", "random", "manual", "cache_aware")
        if cfg.rollout.router.policy not in allowed_policies:
            raise ValueError(
                f"rollout.router.policy must be one of {allowed_policies} "
                f"when rollout.router.enable is true (the peer-address "
                f"whitelist blocks /v1/loads), found {cfg.rollout.router.policy!r}."
            )
        if not cfg.rollout.router.disable_health_check:
            raise ValueError(
                "rollout.router.disable_health_check must be true when "
                "rollout.router.enable is true so periodic /health probes "
                f"do not hit offloaded engines, found "
                f"{cfg.rollout.router.disable_health_check!r}."
            )
        if float(cfg.rollout.router.request_timeout_secs) < float(
            cfg.session_server.generate_timeout_s
        ):
            raise ValueError(
                f"rollout.router.request_timeout_secs "
                f"({cfg.rollout.router.request_timeout_secs}) must be >= "
                f"session_server.generate_timeout_s "
                f"({cfg.session_server.generate_timeout_s})."
            )
        router_pool_idle = _coerce_cfg_float(
            cfg.rollout.router,
            "pool_idle_timeout_secs",
            50.0,
            path="rollout.router",
        )
        if not math.isfinite(router_pool_idle) or router_pool_idle < 0:
            raise ValueError(
                "rollout.router.pool_idle_timeout_secs must be finite and >= 0, "
                f"found {router_pool_idle!r}."
            )
        if cfg.session_server.engine_keep_alive_s <= router_pool_idle:
            raise ValueError(
                f"session_server.engine_keep_alive_s "
                f"({cfg.session_server.engine_keep_alive_s}) must be greater "
                f"than rollout.router.pool_idle_timeout_secs "
                f"({router_pool_idle}) to avoid ECONNRESET on pooled idle "
                "connections."
            )
        try:
            import sglang_router  # noqa: F401
        except ImportError:
            raise ValueError(
                "rollout.router.type 'sglang' requires the sglang_router "
                "package; install it in the training environment."
            )
    else:
        if cfg.session_server.engine_keep_alive_s <= 4:
            raise ValueError(
                f"session_server.engine_keep_alive_s "
                f"({cfg.session_server.engine_keep_alive_s}) must be > 4 when "
                "rollout.router.enable is false: direct backend HTTP clients "
                "hold idle connections for 4.0 s, so 4 or less risks "
                "ECONNRESET on pooled idle connections."
            )


def _validate_agentic_session_server_cfg(cfg: DictConfig, *, only_eval: bool) -> None:
    del only_eval
    _validate_agentic_tokenizer_cfg(cfg)
    if cfg.session_server.transport != "http":
        raise ValueError(
            "session_server.enable currently requires session_server.transport "
            f"'http' for agentic tasks, found {cfg.session_server.transport!r}."
        )
    if cfg.session_server.max_concurrent_requests is not None:
        raise ValueError(
            "session_server.max_concurrent_requests is only used by embodied "
            "SGLang tasks; leave it unset (null) for agentic tasks and control "
            "concurrency via rollout_buffer.max_inflight_groups, found "
            f"{cfg.session_server.max_concurrent_requests!r}."
        )
    if not cfg.runner.get("async_mode", False):
        raise ValueError(
            "session_server.enable requires runner.async_mode: only the "
            "async runner drives the session servers (the synchronous and "
            "eval runners keep the generate channels)."
        )
    if cfg.actor.training_backend not in ("megatron", "fsdp"):
        raise ValueError(
            f"session_server.enable requires actor.training_backend to be "
            f"'megatron' or 'fsdp' (the session payload is assembled by "
            f"MAMegatronActor or MAFSDPActor), found {cfg.actor.training_backend!r}."
        )
    if cfg.rollout.get("pause_mode", None) == "drain":
        raise ValueError(
            "session_server.enable does not support rollout.pause_mode "
            "'drain': drain is implemented by the rollout_serverless "
            "dispatch gate, which is not on the data plane of the session "
            "path. Use 'retract' (default) or 'in_place'."
        )

    # Router defaults: the values validated below are also the ones the
    # session path runs with when the user sets nothing.
    with open_dict(cfg):
        if cfg.rollout.get("router", None) is None:
            cfg.rollout.router = {}
        router_cfg = cfg.rollout.router
        if router_cfg.get("enable", None) is None:
            router_cfg.enable = True
        else:
            router_cfg.enable = bool(router_cfg.enable)
        router_cfg.type = router_cfg.get("type", None) or "sglang"
        router_cfg.policy = router_cfg.get("policy", None) or "manual"
        router_cfg.assignment_mode = (
            router_cfg.get("assignment_mode", None) or "min_load"
        )
        router_cfg.disable_retries = bool(
            True
            if router_cfg.get("disable_retries", None) is None
            else router_cfg.get("disable_retries")
        )
        router_cfg.request_timeout_secs = _coerce_cfg_int(
            router_cfg, "request_timeout_secs", 1800, path="rollout.router"
        )
        # int, not float: the router CLI's argparse declares type=int for
        # max-idle-secs, and str(600.0) would make the process exit at
        # startup.
        router_cfg.max_idle_secs = _coerce_cfg_int(
            router_cfg, "max_idle_secs", 600, path="rollout.router"
        )
        router_cfg.disable_health_check = bool(
            True
            if router_cfg.get("disable_health_check", None) is None
            else router_cfg.get("disable_health_check")
        )
        router_cfg.max_concurrent_requests = _coerce_cfg_int(
            router_cfg, "max_concurrent_requests", -1, path="rollout.router"
        )
        router_cfg.log_level = router_cfg.get("log_level", None) or "warn"

    if not cfg.rollout.router.enable:
        raise ValueError(
            "session_server.enable requires rollout.router.enable to be true "
            "for agentic tasks: the session servers forward generates through "
            "a router so a group's requests stay on one engine."
        )
    if cfg.rollout.router.type != "sglang":
        raise ValueError(
            f"session_server.enable requires rollout.router.type 'sglang': "
            f"the session servers forward generates through a router so a "
            f"group's requests stay on one engine; found "
            f"{cfg.rollout.router.type!r}."
        )
    if cfg.rollout.router.policy not in ("manual", "cache_aware"):
        raise ValueError(
            f"rollout.router.policy must be 'manual' or 'cache_aware' when the "
            f"session server is enabled, found {cfg.rollout.router.policy!r}: the "
            "engines' peer-address whitelist covers only the endpoints "
            "these two policies call."
        )
    if not cfg.rollout.router.disable_health_check:
        raise ValueError(
            "rollout.router.disable_health_check must be true when the "
            "session server is enabled: the router's /health probes generate "
            "tokens, and engine liveness is already watched by the rollout "
            "worker."
        )
    generate_timeouts = [
        float(cfg.session_server.generate_timeout_s),
        *(
            float(settings.generate_timeout_s)
            for settings in cfg.session_server.per_task.values()
        ),
    ]
    if max(generate_timeouts) > float(cfg.rollout.router.request_timeout_secs):
        raise ValueError(
            f"rollout.router.request_timeout_secs "
            f"({cfg.rollout.router.request_timeout_secs}) must be >= "
            f"session_server.generate_timeout_s and every "
            f"session_server.per_task.*.generate_timeout_s (largest found: "
            f"{max(generate_timeouts)}): the router drops a request at its "
            "own timeout before the session server's generate timeout "
            "fires."
        )
    if cfg.cluster.get("auto_scheduler", False):
        raise ValueError(
            "rollout.router 'sglang' cannot run with cluster.auto_scheduler: "
            "auto-scheduler migration moves requests between rollout "
            "instances, which breaks the router's per-group worker pinning."
        )
    # The router's forwarding client holds idle connections for
    # pool_idle_timeout_secs. sglang-router 0.3.x has no such key and
    # hardcodes 50 s (sgl-model-gateway
    # app_context.rs, `.pool_idle_timeout(Duration::from_secs(50))`), so
    # fall back to that hardcoded value; newer routers expose it as a CLI
    # flag with the same default.
    router_pool_idle = _coerce_cfg_float(
        cfg.rollout.router,
        "pool_idle_timeout_secs",
        50.0,
        path="rollout.router",
    )
    if not math.isfinite(router_pool_idle) or router_pool_idle < 0:
        raise ValueError(
            "rollout.router.pool_idle_timeout_secs must be finite and >= 0, "
            f"found {router_pool_idle!r}."
        )
    if cfg.session_server.engine_keep_alive_s <= router_pool_idle:
        raise ValueError(
            f"session_server.engine_keep_alive_s "
            f"({cfg.session_server.engine_keep_alive_s}) must be greater "
            f"than rollout.router.pool_idle_timeout_secs "
            f"({router_pool_idle}): the router's forwarding client would "
            "reuse an idle connection the engine's uvicorn has already "
            "closed (an ECONNRESET race)."
        )
    try:
        import sglang_router  # noqa: F401
    except ImportError:
        raise ValueError(
            "rollout.router.type 'sglang' requires the sglang_router "
            "package; install it in the training environment."
        )
    if cfg.session_server.num_servers < 1 or cfg.session_server.payload_shards < 1:
        raise ValueError(
            f"session_server.num_servers and session_server.payload_shards "
            f"must both be >= 1, found {cfg.session_server.num_servers} and "
            f"{cfg.session_server.payload_shards}."
        )
    component_placement = ModelParallelComponentPlacement(cfg, Cluster())
    if component_placement.rollout_num_model_instances == 1:
        logging.warning(
            "session_server.enable with a single rollout instance: the "
            "router adds a forwarding hop but no routing; it stays "
            "supported so single-node runs need no separate config."
        )


def normalize_disk_offload_cfg(
    raw_disk_offload: Any,
    *,
    validate_ranges: bool = False,
) -> dict[str, Any]:
    """Normalize and validate a ``session_server.disk_offload`` mapping.

    Single source of truth for defaults, unknown-key rejection, strict integer
    and boolean coercion, and range validation shared by
    :func:`validate_session_server_cfg` and :class:`SessionServerWorker`.
    """
    allowed_keys = (
        "compression",
        "dir",
        "io_threads",
        "max_disk_bytes",
        "max_memory_bytes",
        "min_offload_bytes",
        "shared_storage",
    )
    if raw_disk_offload is None:
        normalized: dict[str, Any] = {
            "dir": None,
            "shared_storage": True,
            "max_memory_bytes": 4 * 1024**3,
            "min_offload_bytes": 64 * 1024,
            "max_disk_bytes": 0,
            "io_threads": 4,
            "compression": "none",
        }
    elif not isinstance(raw_disk_offload, (dict, DictConfig)):
        raise ValueError(
            "session_server.disk_offload must be a mapping of disk offload "
            f"settings, found {raw_disk_offload!r}."
        )
    else:
        unknown_keys = sorted(set(raw_disk_offload.keys()) - set(allowed_keys))
        if unknown_keys:
            raise ValueError(
                f"Unexpected keys in session_server.disk_offload: {unknown_keys}; "
                f"expected only {list(allowed_keys)}."
            )
        raw_offload_dir = raw_disk_offload.get("dir", None)
        if raw_offload_dir is not None and not isinstance(raw_offload_dir, str):
            raise ValueError(
                "session_server.disk_offload.dir must be a string path or None, "
                f"found {raw_offload_dir!r}."
            )
        raw_shared = raw_disk_offload.get("shared_storage", True)
        if raw_shared is None:
            resolved_shared = True
        elif type(raw_shared) is not bool:
            raise ValueError(
                "session_server.disk_offload.shared_storage must be a bool, "
                f"found {raw_shared!r}."
            )
        else:
            resolved_shared = raw_shared
        raw_compression = raw_disk_offload.get("compression", "none")
        normalized = {
            "dir": raw_offload_dir.strip() or None if raw_offload_dir else None,
            "shared_storage": resolved_shared,
            "max_memory_bytes": _coerce_cfg_int(
                raw_disk_offload,
                "max_memory_bytes",
                4 * 1024**3,
                path="session_server.disk_offload",
            ),
            "min_offload_bytes": _coerce_cfg_int(
                raw_disk_offload,
                "min_offload_bytes",
                64 * 1024,
                path="session_server.disk_offload",
            ),
            "max_disk_bytes": _coerce_cfg_int(
                raw_disk_offload,
                "max_disk_bytes",
                0,
                path="session_server.disk_offload",
            ),
            "io_threads": _coerce_cfg_int(
                raw_disk_offload,
                "io_threads",
                4,
                path="session_server.disk_offload",
            ),
            "compression": (
                "none" if raw_compression is None else str(raw_compression).lower()
            ),
        }

    if validate_ranges:
        if normalized["max_memory_bytes"] < 0:
            raise ValueError(
                "session_server.disk_offload.max_memory_bytes must be >= 0, "
                f"found {normalized['max_memory_bytes']!r}."
            )
        if normalized["min_offload_bytes"] < 0:
            raise ValueError(
                "session_server.disk_offload.min_offload_bytes must be >= 0, "
                f"found {normalized['min_offload_bytes']!r}."
            )
        if normalized["max_disk_bytes"] < 0:
            raise ValueError(
                "session_server.disk_offload.max_disk_bytes must be >= 0, "
                f"found {normalized['max_disk_bytes']!r}."
            )
        if normalized["io_threads"] < 1:
            raise ValueError(
                "session_server.disk_offload.io_threads must be >= 1, "
                f"found {normalized['io_threads']!r}."
            )
        if normalized["compression"] not in ("none", "lz4", "zstd"):
            raise ValueError(
                "session_server.disk_offload.compression must be 'none', 'lz4', or "
                f"'zstd', found {normalized['compression']!r}."
            )
    return normalized


def validate_session_server_cfg(cfg: DictConfig) -> DictConfig:
    """Fill the session_server defaults and check the enabled path.

    Configs without a ``session_server`` block return unchanged: every
    default below and every check is conditioned on the block (the
    enabled path additionally on ``enable``), so existing yamls never see
    new keys or new failures.
    """
    if cfg.get("session_server", None) is None:
        return cfg

    raw_task_type = str(OmegaConf.select(cfg, "runner.task_type", default="") or "")
    default_task_type = resolve_session_task_type(cfg, allow_unknown=True)
    task_defaults = _SESSION_SERVER_TASK_DEFAULTS.get(
        default_task_type,
        {"transport": "http", "num_servers": 1},
    )
    only_eval = bool(
        OmegaConf.select(cfg, "runner.only_eval", default=False)
        or raw_task_type == "embodied_eval"
    )
    default_transport = task_defaults["transport"]

    with open_dict(cfg):
        session_cfg = cfg.session_server
        session_cfg.enable = bool(session_cfg.get("enable", False))
        session_cfg.transport = str(
            session_cfg.get("transport", default_transport) or default_transport
        )
        if session_cfg.get("group_name", None) is None:
            session_cfg.group_name = "SessionServer"
        session_cfg.node_group = session_cfg.get("node_group", None)
        session_cfg.host = session_cfg.get("host", None) or "0.0.0.0"
        session_cfg.port = _coerce_cfg_int(
            session_cfg, "port", 8030, path="session_server"
        )
        raw_num_servers = session_cfg.get("num_servers", None)
        if raw_num_servers is None:
            session_cfg.num_servers = task_defaults["num_servers"]
        else:
            session_cfg.num_servers = _coerce_cfg_int(
                session_cfg, "num_servers", 1, path="session_server"
            )
        session_cfg.payload_shards = _coerce_cfg_int(
            session_cfg, "payload_shards", 1, path="session_server"
        )
        session_cfg.payload_put_timeout_s = _coerce_cfg_float(
            session_cfg, "payload_put_timeout_s", 300.0, path="session_server"
        )
        session_cfg.max_pending_payload_bytes = _coerce_cfg_int(
            session_cfg,
            "max_pending_payload_bytes",
            512 * 1024 * 1024,
            path="session_server",
        )
        merge_turns = session_cfg.get("merge_continuous_turns", "auto")
        if merge_turns != "auto" and type(merge_turns) is not bool:
            raise ValueError(
                "session_server.merge_continuous_turns must be 'auto' or a bool, "
                f"found {merge_turns!r}."
            )
        session_cfg.merge_continuous_turns = merge_turns
        suppress_visual = session_cfg.get("suppress_visual_special_tokens", False)
        if type(suppress_visual) is not bool:
            raise ValueError(
                "session_server.suppress_visual_special_tokens must be a bool, "
                f"found {suppress_visual!r}."
            )
        session_cfg.suppress_visual_special_tokens = suppress_visual
        session_cfg.generate_timeout_s = _coerce_cfg_float(
            session_cfg, "generate_timeout_s", 600.0, path="session_server"
        )
        raw_max_concurrent = session_cfg.get("max_concurrent_requests", None)
        session_cfg.max_concurrent_requests = (
            None
            if raw_max_concurrent is None
            else _coerce_cfg_int(
                session_cfg, "max_concurrent_requests", 1, path="session_server"
            )
        )
        session_cfg.http_max_retries = _coerce_cfg_int(
            session_cfg,
            "http_max_retries",
            5 if only_eval else 0,
            path="session_server",
        )
        session_cfg.http_retry_backoff_s = _coerce_cfg_float(
            session_cfg, "http_retry_backoff_s", 1.0, path="session_server"
        )
        # Whole seconds: uvicorn's timeout_keep_alive and sglang's EnvInt
        # SGLANG_TIMEOUT_KEEP_ALIVE both take ints, and str() of a float
        # fails EnvInt's parse (it warns and falls back to its default).
        # Integer-valued floats normalize here; the enabled-path check
        # below rejects fractional values.
        for name, default in (("keep_alive_s", 5), ("engine_keep_alive_s", 120)):
            raw_value = session_cfg.get(name, None)
            value = default if raw_value is None else raw_value
            if isinstance(value, float) and value.is_integer():
                value = int(value)
            session_cfg[name] = value
        raw_per_task = session_cfg.get("per_task", None)
        if raw_per_task is None:
            session_cfg.per_task = {}
        elif not isinstance(raw_per_task, (dict, DictConfig)):
            raise ValueError(
                "session_server.per_task must be a mapping of task settings, "
                f"found {raw_per_task!r}."
            )
        for task_name, task_settings in session_cfg.per_task.items():
            if not isinstance(task_settings, (dict, DictConfig)):
                raise ValueError(
                    f"session_server.per_task.{task_name} must be a mapping, "
                    f"found {task_settings!r}."
                )
            # A per-task entry without its own timeout falls back to the
            # default one, so the worker can read it unconditionally.
            if task_settings.get("generate_timeout_s", None) is None:
                task_settings.generate_timeout_s = session_cfg.generate_timeout_s
        session_cfg.verify_assembly = bool(session_cfg.get("verify_assembly", False))
        session_cfg.topk_log_probs = _coerce_cfg_int(
            session_cfg, "topk_log_probs", 0, path="session_server"
        )
        raw_use_media_urls = session_cfg.get("use_media_urls", True)
        session_cfg.use_media_urls = (
            True if raw_use_media_urls is None else bool(raw_use_media_urls)
        )
        if "max_media_store_bytes" not in session_cfg:
            session_cfg.max_media_store_bytes = 8 * 1024**3
        elif session_cfg.max_media_store_bytes is not None:
            session_cfg.max_media_store_bytes = _coerce_cfg_int(
                session_cfg,
                "max_media_store_bytes",
                8 * 1024**3,
                path="session_server",
            )
        default_image_cache_bytes = 2 * 1024**3
        if "max_image_cache_bytes" not in session_cfg:
            session_cfg.max_image_cache_bytes = default_image_cache_bytes
        elif session_cfg.max_image_cache_bytes is not None:
            session_cfg.max_image_cache_bytes = _coerce_cfg_int(
                session_cfg,
                "max_image_cache_bytes",
                default_image_cache_bytes,
                path="session_server",
            )
        # Checked before the conversion: dict() of anything else raises a
        # TypeError naming the call, not the config key.
        chat_template_kwargs = session_cfg.get("chat_template_kwargs", None)
        if chat_template_kwargs is not None and not isinstance(
            chat_template_kwargs, (dict, DictConfig)
        ):
            raise ValueError(
                f"session_server.chat_template_kwargs must be a mapping of chat "
                f"template arguments, found {chat_template_kwargs!r}."
            )
        session_cfg.chat_template_kwargs = dict(chat_template_kwargs or {})
        session_cfg.disk_offload = normalize_disk_offload_cfg(
            session_cfg.get("disk_offload", None),
            validate_ranges=False,
        )
    if not cfg.session_server.enable:
        return cfg

    if cfg.session_server.transport not in ("channel", "http"):
        raise ValueError(
            "session_server.transport must be 'channel' or 'http', "
            f"found {cfg.session_server.transport!r}."
        )
    if (
        cfg.session_server.num_servers is not None
        and cfg.session_server.num_servers < 1
    ):
        raise ValueError(
            "session_server.num_servers must be >= 1 or None, "
            f"found {cfg.session_server.num_servers!r}."
        )
    if cfg.session_server.payload_shards < 1:
        raise ValueError(
            "session_server.payload_shards must be >= 1, "
            f"found {cfg.session_server.payload_shards!r}."
        )
    if cfg.session_server.topk_log_probs < 0:
        raise ValueError(
            "session_server.topk_log_probs must be >= 0, "
            f"found {cfg.session_server.topk_log_probs!r}."
        )
    if cfg.session_server.http_max_retries < 0:
        raise ValueError(
            "session_server.http_max_retries must be >= 0, "
            f"found {cfg.session_server.http_max_retries!r}."
        )
    if (
        not math.isfinite(cfg.session_server.http_retry_backoff_s)
        or cfg.session_server.http_retry_backoff_s < 0
    ):
        raise ValueError(
            "session_server.http_retry_backoff_s must be finite and >= 0, "
            f"found {cfg.session_server.http_retry_backoff_s!r}."
        )
    if (
        not math.isfinite(cfg.session_server.generate_timeout_s)
        or cfg.session_server.generate_timeout_s <= 0
    ):
        raise ValueError(
            "session_server.generate_timeout_s must be finite and > 0, "
            f"found {cfg.session_server.generate_timeout_s!r}."
        )
    for task_name, task_settings in cfg.session_server.per_task.items():
        task_timeout = _coerce_cfg_float(
            task_settings,
            "generate_timeout_s",
            cfg.session_server.generate_timeout_s,
            path=f"session_server.per_task.{task_name}",
        )
        if not math.isfinite(task_timeout) or task_timeout <= 0:
            raise ValueError(
                f"session_server.per_task.{task_name}.generate_timeout_s must be "
                f"finite and > 0, found {task_timeout!r}."
            )
        with open_dict(task_settings):
            task_settings.generate_timeout_s = task_timeout
    if (
        not math.isfinite(cfg.session_server.payload_put_timeout_s)
        or cfg.session_server.payload_put_timeout_s <= 0
    ):
        raise ValueError(
            "session_server.payload_put_timeout_s must be finite and > 0, "
            f"found {cfg.session_server.payload_put_timeout_s!r}."
        )
    if cfg.session_server.max_pending_payload_bytes <= 0:
        raise ValueError(
            "session_server.max_pending_payload_bytes must be > 0, "
            f"found {cfg.session_server.max_pending_payload_bytes!r}."
        )
    if (
        cfg.session_server.max_media_store_bytes is not None
        and cfg.session_server.max_media_store_bytes <= 0
    ):
        raise ValueError(
            "session_server.max_media_store_bytes must be a positive int "
            f"or None, found {cfg.session_server.max_media_store_bytes!r}."
        )
    normalize_disk_offload_cfg(cfg.session_server.disk_offload, validate_ranges=True)
    if (
        cfg.session_server.disk_offload.dir is not None
        and default_task_type != "agentic"
    ):
        raise ValueError(
            "session_server.disk_offload.dir is currently supported only for agentic "
            f"session servers, found task_type={default_task_type!r}."
        )
    if (
        cfg.session_server.max_image_cache_bytes is not None
        and cfg.session_server.max_image_cache_bytes < 0
    ):
        raise ValueError(
            "session_server.max_image_cache_bytes must be a non-negative int "
            f"or None, found {cfg.session_server.max_image_cache_bytes!r}."
        )
    if (
        cfg.session_server.verify_assembly
        and cfg.session_server.suppress_visual_special_tokens
    ):
        raise ValueError(
            "session_server.verify_assembly=True cannot be combined with "
            "session_server.suppress_visual_special_tokens=True: visual token "
            "suppression injects logit_bias into forwarded sampling_params."
        )
    if (
        cfg.session_server.max_concurrent_requests is not None
        and cfg.session_server.max_concurrent_requests < 1
    ):
        raise ValueError(
            "session_server.max_concurrent_requests must be >= 1 or None, "
            f"found {cfg.session_server.max_concurrent_requests!r}."
        )
    for name in ("keep_alive_s", "engine_keep_alive_s"):
        if (
            not isinstance(cfg.session_server[name], int)
            or isinstance(cfg.session_server[name], bool)
            or cfg.session_server[name] <= 0
        ):
            raise ValueError(
                f"session_server.{name} must be a positive whole number of seconds "
                f"(uvicorn's timeout_keep_alive and sglang's "
                f"SGLANG_TIMEOUT_KEEP_ALIVE both take ints), found "
                f"{cfg.session_server[name]!r}."
            )
    if cfg.session_server.transport == "http" and cfg.session_server.keep_alive_s <= 1:
        raise ValueError(
            f"session_server.keep_alive_s must be > 1, found "
            f"{cfg.session_server.keep_alive_s}: the session server's HTTP "
            "clients hold idle connections one second shorter than this, "
            "and a value of 1 or less leaves them no keepalive window."
        )

    rollout_backend = OmegaConf.select(cfg, "rollout.rollout_backend", default=None)
    if rollout_backend is not None and rollout_backend != "sglang":
        raise ValueError(
            f"session_server.enable requires rollout.rollout_backend 'sglang', "
            f"found {rollout_backend!r}."
        )
    backend_type = OmegaConf.select(
        cfg, "rollout.sglang.backend_type", default="engine"
    )
    if backend_type != "server":
        raise ValueError(
            f"session_server.enable requires rollout.sglang.backend_type "
            f"'server', found {backend_type!r}: the session servers forward "
            "generates to the engines' HTTP frontends."
        )
    sglang_cfg = OmegaConf.select(cfg, "rollout.sglang", default=None)
    if sglang_cfg is not None:
        from rlinf.workers.rollout.sglang.server_args import validate_env

        validate_env(
            sglang_cfg.get("env", None),
            backend_type=sglang_cfg.get("backend_type", "engine"),
            session_server_enabled=True,
        )

    session_task_type = resolve_session_task_type(cfg)
    if session_task_type == "agentic":
        _validate_agentic_session_server_cfg(cfg, only_eval=only_eval)
    elif session_task_type == "embodied":
        _validate_embodied_session_server_cfg(cfg, only_eval=only_eval)
    else:
        raise ValueError(
            f"session_server.enable is not supported for runner.task_type "
            f"{raw_task_type or session_task_type!r}."
        )
    return cfg


def validate_score_centering_cfg(cfg: DictConfig) -> DictConfig:
    """Validate algorithm score-centering settings."""
    if not bool(OmegaConf.select(cfg, "algorithm.score_centering", default=False)):
        return cfg

    task_type = OmegaConf.select(cfg, "runner.task_type", default=None)
    if bool(OmegaConf.select(cfg, "runner.only_eval", default=False)) or task_type in (
        "embodied_eval",
        "reasoning_eval",
    ):
        return cfg

    if task_type is not None and task_type != "reasoning":
        raise ValueError(
            "algorithm.score_centering=True is only supported for "
            f"runner.task_type='reasoning', found {task_type!r}."
        )

    backend = OmegaConf.select(cfg, "actor.training_backend", default=None)
    is_dynamic = OmegaConf.select(
        cfg, "agentloop.is_dynamic_rollout_batch", default=None
    )

    loss_type = OmegaConf.select(cfg, "algorithm.loss_type", default=None)
    if not isinstance(loss_type, str) or loss_type.lower() != "reinforce":
        raise ValueError(
            "algorithm.score_centering=True requires "
            f"algorithm.loss_type='reinforce', found {loss_type!r}."
        )
    if bool(OmegaConf.select(cfg, "algorithm.importance_sampling_fix", default=False)):
        raise ValueError(
            "algorithm.score_centering=True cannot be combined with "
            "algorithm.importance_sampling_fix=True."
        )
    if backend is not None and backend != "fsdp":
        raise ValueError(
            "algorithm.score_centering=True requires "
            f"actor.training_backend='fsdp', found {backend!r}."
        )
    if (
        OmegaConf.select(cfg, "actor", default=None) is not None
        or is_dynamic is not None
    ) and not bool(is_dynamic):
        raise ValueError(
            "algorithm.score_centering=True requires "
            "agentloop.is_dynamic_rollout_batch=True (MAFSDPActor)."
        )

    # Match SGLangWorker.get_default_sampling_params() precedence: rollout
    # overrides algorithm when present.
    rollout_sampling_cfg = OmegaConf.select(
        cfg, "rollout.sampling_params", default=None
    )
    algo_sampling_cfg = OmegaConf.select(cfg, "algorithm.sampling_params", default=None)
    sampling_cfg = (
        rollout_sampling_cfg
        if rollout_sampling_cfg is not None
        else (algo_sampling_cfg if algo_sampling_cfg is not None else {})
    )
    raw_temp = sampling_cfg.get("temperature", 1.0)
    if (
        isinstance(raw_temp, bool)
        or not isinstance(raw_temp, (int, float))
        or not math.isfinite(float(raw_temp))
        or float(raw_temp) <= 0.0
    ):
        raise ValueError(
            "algorithm.score_centering=True requires stochastic full-support "
            f"sampling (temperature > 0), found temperature={raw_temp!r}."
        )
    if rollout_sampling_cfg is not None:
        algo_temp = OmegaConf.select(
            cfg, "algorithm.sampling_params.temperature", default=None
        )
        if (
            isinstance(algo_temp, bool)
            or not isinstance(algo_temp, (int, float))
            or not math.isfinite(float(algo_temp))
            or float(algo_temp) <= 0.0
            or float(algo_temp) != float(raw_temp)
        ):
            raise ValueError(
                "algorithm.score_centering=True requires "
                "rollout.sampling_params.temperature to match "
                "algorithm.sampling_params.temperature, found "
                f"rollout={raw_temp!r}, algorithm={algo_temp!r}."
            )
    do_sample = sampling_cfg.get("do_sample", True)
    if do_sample is False:
        raise ValueError(
            "algorithm.score_centering=True requires stochastic full-support "
            "sampling (do_sample=True), found do_sample=False."
        )
    use_greedy = sampling_cfg.get("use_greedy", False)
    if use_greedy is True:
        raise ValueError(
            "algorithm.score_centering=True requires stochastic full-support "
            "sampling (use_greedy=False), found use_greedy=True."
        )
    raw_top_p = sampling_cfg.get("top_p", 1.0)
    if raw_top_p is not None and (
        isinstance(raw_top_p, bool)
        or not isinstance(raw_top_p, (int, float))
        or not math.isfinite(float(raw_top_p))
        or float(raw_top_p) != 1.0
    ):
        raise ValueError(
            "algorithm.score_centering=True requires full-support "
            f"sampling (top_p=1.0), found top_p={raw_top_p!r}."
        )
    raw_top_k = sampling_cfg.get("top_k", -1)
    if raw_top_k is not None and (
        isinstance(raw_top_k, bool) or not isinstance(raw_top_k, int) or raw_top_k != -1
    ):
        raise ValueError(
            "algorithm.score_centering=True requires full-support "
            f"sampling (top_k=-1), found top_k={raw_top_k!r}."
        )
    raw_min_p = sampling_cfg.get("min_p", None)
    if raw_min_p is not None and (
        isinstance(raw_min_p, bool)
        or not isinstance(raw_min_p, (int, float))
        or not math.isfinite(float(raw_min_p))
        or float(raw_min_p) != 0.0
    ):
        raise ValueError(
            "algorithm.score_centering=True requires full-support "
            f"sampling (min_p=0.0 or null), found min_p={raw_min_p!r}."
        )
    raw_rep_pen = sampling_cfg.get("repetition_penalty", None)
    if raw_rep_pen is not None and (
        isinstance(raw_rep_pen, bool)
        or not isinstance(raw_rep_pen, (int, float))
        or not math.isfinite(float(raw_rep_pen))
        or float(raw_rep_pen) != 1.0
    ):
        raise ValueError(
            "algorithm.score_centering=True requires full-support "
            "sampling (repetition_penalty=1.0 or null), "
            f"found repetition_penalty={raw_rep_pen!r}."
        )
    if not bool(OmegaConf.select(cfg, "session_server.enable", default=False)):
        raise ValueError(
            "algorithm.score_centering=True requires session_server.enable=True "
            "with session_server.topk_log_probs > 0: no rollout worker without "
            "session_server currently populates rollout_topk_ids / "
            "rollout_topk_logprobs."
        )
    session_cfg = OmegaConf.select(cfg, "session_server", default=None)
    topk_log_probs = _coerce_cfg_int(
        session_cfg, "topk_log_probs", 0, path="session_server"
    )
    if topk_log_probs <= 0:
        raise ValueError(
            "algorithm.score_centering=True requires "
            f"session_server.topk_log_probs > 0, found {topk_log_probs!r}."
        )
    if bool(
        OmegaConf.select(
            cfg, "session_server.suppress_visual_special_tokens", default=False
        )
    ):
        raise ValueError(
            "algorithm.score_centering=True requires full-support sampling "
            "and cannot be combined with "
            "session_server.suppress_visual_special_tokens=True."
        )
    return cfg


def validate_reasoning_eval_cfg(cfg: DictConfig) -> DictConfig:
    session_cfg = cfg.get("session_server", None)
    if session_cfg is not None and session_cfg.get("enable", False):
        raise ValueError(
            "session_server.enable is not supported for runner.task_type "
            "'reasoning_eval': only the asynchronous training runner drives "
            "the session servers."
        )
    with open_dict(cfg):
        assert cfg.runner.seq_length > cfg.data.max_prompt_length, (
            f"runner.seq_length ({cfg.runner.seq_length}) must be greater than data.max_prompt_length ({cfg.data.max_prompt_length})"
        )
        _inherit_rollout_model_path(cfg.rollout, cfg.get("actor", None))
        cfg.rollout = validate_rollout_cfg(cfg.rollout, cfg.algorithm)
    return cfg


def validate_coding_online_rl_cfg(cfg: DictConfig) -> DictConfig:
    assert SupportedModel(cfg.rollout.model.model_type) == SupportedModel.QWEN2_5, (
        f"Model type {cfg.rollout.model.model_type} is not supported"
    )

    assert cfg.algorithm.recompute_logprobs or cfg.rollout.return_logprobs, (
        "One of `algorithm.recompute_logprobs` or `rollout.return_logprobs` must be True to compute `prev_logprobs`."
    )

    if cfg.algorithm.recompute_logprobs and cfg.rollout.return_logprobs:
        assert cfg.algorithm.get("importance_sampling_fix", False), (
            "Importance sampling fix must be enabled if both `algorithm.recompute_logprobs` and `rollout.return_logprobs` are True."
        )

    assert cfg.algorithm.recompute_logprobs, (
        "Online coding task must use recompute_logprobs"
    )

    assert cfg.actor.training_backend == "megatron", (
        "Online coding task must use megatron training backend"
    )

    cluster = Cluster()
    component_placement = ModelParallelComponentPlacement(cfg, cluster)
    assert component_placement.placement_mode == PlacementMode.DISAGGREGATED, (
        "Online coding task must use disaggregated placement mode"
    )

    with open_dict(cfg):
        cfg.algorithm.training_batch_size_per_gpu = cfg.algorithm.get(
            "training_batch_size_per_gpu", 1
        )
        cfg.algorithm.n_minibatches = cfg.algorithm.get("n_minibatches", 1)
        cfg.algorithm.max_num_gen_batches = cfg.algorithm.get("max_num_gen_batches", 1)
        cfg.actor.micro_batch_size = cfg.algorithm.training_batch_size_per_gpu
        cfg.actor.global_batch_size = (
            cfg.data.rollout_batch_size
            * cfg.algorithm.group_size
            // cfg.algorithm.n_minibatches
        )
        assert cfg.actor.micro_batch_size >= 1
        assert cfg.actor.global_batch_size >= 1
        assert cfg.runner.seq_length > cfg.data.max_prompt_length, (
            f"runner.seq_length ({cfg.runner.seq_length}) must be greater than data.max_prompt_length ({cfg.data.max_prompt_length})"
        )

        # add configs for importance sampling fix
        cfg.algorithm.recompute_logprobs = (
            cfg.algorithm.recompute_logprobs
            or cfg.algorithm.get("importance_sampling_fix", False)
        )
        _validate_importance_sampling_cfg(cfg.algorithm)
        _validate_ppo_clip_cfg(cfg.algorithm)

        cfg.rollout = validate_rollout_cfg(
            cfg.rollout, cfg.algorithm, cfg.get("actor", None)
        )
    return cfg


def adv_normalizes_over_batch(adv_type: Optional[str]) -> bool:
    """Whether an advantage estimator normalizes over the batch it is given.

    These estimators honor ``algorithm.normalize_advantages``, so
    ``algorithm.adv_norm_scope`` can widen their batch to every env. Group
    estimators normalize within each group instead.
    """
    return bool(adv_type) and adv_type.lower() in ("gae", "raw")


def adv_requires_group_baseline(
    adv_type: Optional[str], use_reinpp_baseline: bool = False
) -> bool:
    """Whether an advantage estimator draws its baseline from within-group
    statistics and therefore requires ``algorithm.group_size > 1``.

    GRPO and GRPO-dynamic always normalize each reward against its group, so a
    group of one leaves nothing to compare against. ReinForce++ only subtracts a
    per-group mean when its baseline mode is enabled (``use_reinpp_baseline``);
    plain ReinForce++ normalizes over the whole batch and is exempt.

    ``adv_type`` is lower-cased to match how :func:`get_adv_and_returns`
    dispatches, so a differently-cased name cannot slip past the guard and still
    reach the group-based estimator. Offline configs leave it unset, which
    selects no estimator and therefore needs no group.
    """
    if not adv_type:
        return False
    key = adv_type.lower()
    if key == "reinpp":
        return bool(use_reinpp_baseline)
    spec = _load_advantage_specs().get(key)
    if spec is not None:
        return spec.requires_group_baseline
    return False


def _validate_lm_head_chunk_size(cfg: DictConfig) -> None:
    chunk_size = OmegaConf.select(cfg, "actor.model.lm_head_chunk_size", default=0)
    if chunk_size is None:
        chunk_size = 0
    if type(chunk_size) is not int or chunk_size < 0:
        raise ValueError("actor.model.lm_head_chunk_size must be a nonnegative integer")
    if chunk_size:
        task_type = OmegaConf.select(cfg, "runner.task_type", default=None)
        training_backend = OmegaConf.select(cfg, "actor.training_backend", default=None)
        if training_backend != "megatron" or task_type not in (
            "reasoning",
            "coding_online_rl",
        ):
            raise ValueError(
                "actor.model.lm_head_chunk_size is supported only for Megatron RL "
                f"tasks, got training_backend={training_backend!r}, "
                f"task_type={task_type!r}"
            )
        if OmegaConf.select(cfg, "algorithm.entropy_bonus", default=0) != 0:
            raise ValueError("Chunked LM head supports entropy for logging only")

    critic_chunk_size = OmegaConf.select(
        cfg, "critic.model.lm_head_chunk_size", default=0
    )
    if critic_chunk_size is not None and critic_chunk_size != 0:
        raise ValueError(
            "critic.model.lm_head_chunk_size is not supported for critic models"
        )


def _get_policy_loss_spec(loss_type: Optional[str]):
    """Return the registered PolicyLossSpec for ``loss_type``, or None."""
    if not isinstance(loss_type, str):
        return None
    import rlinf.algorithms.losses  # noqa: F401
    from rlinf.algorithms.registry import LOSS_REGISTRY, get_policy_loss_spec

    load_user_extension_module()
    if loss_type.lower() not in LOSS_REGISTRY:
        return None
    return get_policy_loss_spec(loss_type)


def _validate_importance_sampling_cfg(
    algorithm_cfg: DictConfig, *, is_dynamic_rollout_batch: bool = False
) -> None:
    """Validate ``algorithm.importance_sampling_fix`` requirements."""
    if not algorithm_cfg.get("importance_sampling_fix", False):
        return
    if is_dynamic_rollout_batch:
        raise ValueError(
            "Dynamic rollout batch multi-agent actors do not support "
            "algorithm.importance_sampling_fix=True."
        )
    loss_type = algorithm_cfg.get("loss_type", None)
    loss_spec = _get_policy_loss_spec(loss_type)
    assert loss_spec is not None and loss_spec.supports_importance_sampling_fix, (
        "Expected a policy loss registered with "
        "supports_importance_sampling_fix=True with "
        "algorithm.importance_sampling_fix=True, "
        f"got {loss_type!r}."
    )
    importance_sampling_clip = algorithm_cfg.get("importance_sampling_clip", None)
    assert (
        isinstance(importance_sampling_clip, (int, float))
        and not isinstance(importance_sampling_clip, bool)
        and math.isfinite(importance_sampling_clip)
        and importance_sampling_clip > 0
    ), (
        "Expected a positive algorithm.importance_sampling_clip with "
        "algorithm.importance_sampling_fix=True, "
        f"got {importance_sampling_clip!r}."
    )
    assert algorithm_cfg.get("recompute_logprobs", False), (
        "Expected algorithm.recompute_logprobs=True with "
        "algorithm.importance_sampling_fix=True, got "
        f"{algorithm_cfg.get('recompute_logprobs')!r}."
    )


def _validate_loss_agg_cfg(
    algorithm_cfg: DictConfig,
    critic_cfg: Optional[DictConfig] = None,
    task_type: Optional[str] = None,
) -> None:
    """Validate ``algorithm.loss_agg_func``, ``loss_agg_norm_constant``, and loss scaling."""
    from rlinf.algorithms.registry import get_loss_agg_func
    from rlinf.utils.utils import (
        masked_mean,
        validate_positive_norm_constant,
        validate_valid_token_scale_cfg,
    )

    norm_constant = algorithm_cfg.get("loss_agg_norm_constant", None)
    if norm_constant is not None:
        validate_positive_norm_constant(
            norm_constant, "algorithm.loss_agg_norm_constant"
        )

    use_valid_token_scale = validate_valid_token_scale_cfg(algorithm_cfg)
    if use_valid_token_scale and task_type == "embodied":
        raise ValueError(
            "algorithm.use_valid_token_scale=True is not supported for "
            "runner.task_type='embodied'."
        )
    if (critic_cfg or {}).get("use_critic_model", False) and algorithm_cfg.get(
        "loss_scales"
    ):
        raise ValueError(
            "critic.use_critic_model=True cannot be combined with "
            f"non-empty algorithm.loss_scales={algorithm_cfg.get('loss_scales')!r}."
        )

    loss_agg_func = algorithm_cfg.get("loss_agg_func", None)
    if loss_agg_func is not None:
        load_user_extension_module()
        resolved = get_loss_agg_func(loss_agg_func, algorithm_cfg=algorithm_cfg)
        if use_valid_token_scale and resolved is not masked_mean:
            raise ValueError(
                "algorithm.use_valid_token_scale=True requires "
                f"algorithm.loss_agg_func='token-mean', got {loss_agg_func!r}."
            )


def _validate_ppo_clip_cfg(algorithm_cfg: DictConfig) -> None:
    """Validate PPO dual-clip and log-ratio clipping options in ``algorithm``."""
    from rlinf.algorithms.utils import resolve_clip_ratio_c

    resolve_clip_ratio_c(algorithm_cfg.get("clip_ratio_c", None))
    clip_min = algorithm_cfg.get("clip_log_ratio_min", None)
    clip_max = algorithm_cfg.get("clip_log_ratio_max", None)
    for name, value in (
        ("algorithm.clip_log_ratio_min", clip_min),
        ("algorithm.clip_log_ratio_max", clip_max),
    ):
        if value is None:
            continue
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError(
                f"Expected {name} to be None or a finite number, got {value!r}."
            )
    if (
        clip_min is not None
        and clip_max is not None
        and float(clip_min) > float(clip_max)
    ):
        raise ValueError(
            "Expected algorithm.clip_log_ratio_min <= algorithm.clip_log_ratio_max, "
            f"got {clip_min!r} > {clip_max!r}."
        )


def validate_cfg(cfg: DictConfig) -> DictConfig:
    load_user_extension_module()
    OmegaConf.set_struct(cfg, True)

    with open_dict(cfg):
        cfg.runner.per_worker_log = cfg.runner.get("per_worker_log", False)
        cfg.runner.per_worker_log_path = None
        if cfg.runner.per_worker_log:
            cfg.runner.per_worker_log_path = os.path.join(
                cfg.runner.logger.log_path, "worker_logs"
            )
        max_ckpt_to_keep = cfg.runner.get("max_ckpt_to_keep", None)
        if max_ckpt_to_keep is not None:
            if isinstance(max_ckpt_to_keep, bool) or not isinstance(
                max_ckpt_to_keep, int
            ):
                raise ValueError(
                    "runner.max_ckpt_to_keep must be an integer or None, "
                    f"got {max_ckpt_to_keep!r}."
                )
        cfg.runner.max_ckpt_to_keep = max_ckpt_to_keep
        enable_per_step_save = cfg.runner.get("enable_per_step_save", False)
        if not isinstance(enable_per_step_save, bool):
            raise ValueError(
                "runner.enable_per_step_save must be a boolean, "
                f"got {enable_per_step_save!r}."
            )
        cfg.runner.enable_per_step_save = enable_per_step_save
        profiling_cfg = cfg.cluster.get("profiling", None)
        if profiling_cfg is not None and bool(profiling_cfg.get("enabled", True)):
            if not profiling_cfg.get("output_dir", None):
                cfg.cluster.profiling.output_dir = os.path.abspath(
                    os.path.join(
                        cfg.runner.logger.log_path,
                        cfg.runner.logger.experiment_name,
                        "profiling",
                    )
                )

    # Tracing defaults. The tracer is a cluster manager, so its config lives under
    # `cluster.tracer` and is launched by the Cluster below when enabled.
    with open_dict(cfg):
        if "tracer" not in cfg.cluster:
            cfg.cluster.tracer = {}
        cfg.cluster.tracer.enable = bool(cfg.cluster.tracer.get("enable", False))
        if cfg.cluster.tracer.enable and not cfg.cluster.tracer.get(
            "output_file", None
        ):
            cfg.cluster.tracer.output_file = os.path.join(
                cfg.runner.logger.log_path,
                cfg.runner.logger.experiment_name,
                "trace/trace_events.jsonl",
            )

    assert cfg.runner.task_type in SUPPORTED_TASK_TYPE, (
        f"task_type must be one of {SUPPORTED_TASK_TYPE}"
    )
    if cfg.runner.task_type != "reasoning":
        if cfg.runner.enable_per_step_save:
            raise ValueError(
                "runner.enable_per_step_save requires runner.task_type='reasoning', "
                f"got {cfg.runner.task_type!r}."
            )
        for role in ("actor", "critic"):
            if role == "critic" and not OmegaConf.select(
                cfg, "critic.use_critic_model"
            ):
                continue
            backend = OmegaConf.select(cfg, f"{role}.training_backend")
            section = "fsdp_config" if backend == "fsdp" else "megatron"
            async_key = f"{role}.{section}.async_save"
            if OmegaConf.select(cfg, async_key):
                raise ValueError(
                    f"{async_key} requires runner.task_type='reasoning', "
                    f"got {cfg.runner.task_type!r}."
                )
    if (
        OmegaConf.select(cfg, "critic.use_critic_model")
        and OmegaConf.select(cfg, "critic.training_backend") == "fsdp"
        and OmegaConf.select(cfg, "critic.fsdp_config.async_save") is True
    ):
        raise ValueError("FSDP async_save is supported only for the actor, got critic.")
    cfg = validate_score_centering_cfg(cfg)

    # Init cluster
    Cluster(
        cluster_cfg=cfg.cluster,
        distributed_log_dir=cfg.runner.per_worker_log_path,
    )

    only_eval = cfg.runner.get("only_eval", False) or cfg.runner.task_type in {
        "embodied_eval",
        "reasoning_eval",
    }
    algorithm_cfg = cfg.get("algorithm", None) or {}
    if not only_eval and cfg.runner.task_type != "embodied":
        if algorithm_cfg.get("kl_clip_target") is not None:
            raise ValueError(
                "algorithm.kl_clip_target is only supported for runner.task_type='embodied', "
                f"got {cfg.runner.task_type!r}."
            )
        raw_kl_stop = algorithm_cfg.get("kl_stop")
        if isinstance(raw_kl_stop, Mapping) and raw_kl_stop.get("enabled", False):
            raise ValueError(
                "algorithm.kl_stop is only supported for runner.task_type='embodied', "
                f"got {cfg.runner.task_type!r}."
            )
    _validate_lm_head_chunk_size(cfg)
    _validate_use_fp32_head(cfg)
    _validate_activation_cpu_offload_scope(cfg)
    _validate_grpo_std_floor(cfg.get("algorithm", None))
    if cfg.runner.task_type not in ("embodied", "embodied_eval", "offline"):
        if _parse_rollout_match_actor_precision(cfg):
            raise ValueError(
                "rollout.match_actor_precision=True is only supported for "
                f"embodied and offline tasks, got task_type={cfg.runner.task_type!r}."
            )
    actor_hf_config = None
    if OmegaConf.select(
        cfg, "actor.training_backend"
    ) == "megatron" and cfg.runner.task_type not in ("embodied_eval", "reasoning_eval"):
        from transformers import AutoConfig

        if cfg.runner.task_type == "sft":
            actor_hf_path = OmegaConf.select(cfg, "actor.model.model_path")
            model_path_key = "actor.model.model_path"
        else:
            _inherit_rollout_model_path(cfg.rollout, cfg.actor)
            actor_hf_path = OmegaConf.select(cfg, "rollout.model.model_path")
            model_path_key = "rollout.model.model_path"
        if actor_hf_path is None:
            raise ValueError(
                f"{model_path_key} must be specified for Megatron training; got None."
            )
        actor_hf_config = AutoConfig.from_pretrained(
            actor_hf_path, trust_remote_code=True
        )
        _resolve_megatron_model_type(cfg.actor.model, actor_hf_config)
        _validate_megatron_mtp_cfg(cfg.actor)
    if cfg.runner.task_type == "embodied":
        cfg = validate_embodied_cfg(cfg)
    elif cfg.runner.task_type == "embodied_eval":
        with open_dict(cfg):
            cfg.runner.only_eval = True
        cfg = validate_embodied_cfg(cfg)
        return cfg
    elif cfg.runner.task_type == "reasoning":
        cfg = validate_reasoning_cfg(cfg)
        if cfg.get("env", None) is not None or cfg.get("sandboxes", None) is not None:
            validate_env_sandbox_cfg(cfg)
    elif cfg.runner.task_type == "coding_online_rl":
        cfg = validate_coding_online_rl_cfg(cfg)
        if cfg.get("env", None) is not None or cfg.get("sandboxes", None) is not None:
            validate_env_sandbox_cfg(cfg)
    elif cfg.runner.task_type == "reasoning_eval":
        cfg = validate_reasoning_eval_cfg(cfg)
        if cfg.get("env", None) is not None or cfg.get("sandboxes", None) is not None:
            validate_env_sandbox_cfg(cfg)
        return cfg
    elif cfg.runner.task_type == "sft":
        cfg = validate_sft_cfg(cfg)
    elif cfg.runner.task_type == "offline":
        cfg = validate_offline_cfg(cfg)

    if cfg.runner.task_type in ("reasoning", "coding_online_rl") and not cfg.runner.get(
        "only_eval", False
    ):
        _validate_sglang_offload_speculative_cfg(cfg)

    if cfg.runner.task_type != "sft" and not cfg.runner.get("only_eval", False):
        if adv_requires_group_baseline(
            cfg.algorithm.adv_type,
            cfg.algorithm.get("use_reinpp_baseline", False),
        ):
            assert cfg.algorithm.group_size > 1, (
                f"algorithm.adv_type={cfg.algorithm.adv_type!r} uses a "
                f"within-group baseline and requires algorithm.group_size > 1, "
                f"got {cfg.algorithm.group_size}."
            )
        if cfg.runner.task_type != "offline" and cfg.get("algorithm", None) is not None:
            _validate_loss_agg_cfg(
                cfg.algorithm,
                cfg.get("critic", None),
                task_type=cfg.runner.task_type,
            )

    assert cfg.actor.training_backend in SUPPORTED_TRAINING_BACKENDS, (
        f"Unsupported training_backend {cfg.actor.training_backend}. Supported training backends are {SUPPORTED_TRAINING_BACKENDS}."
    )

    if cfg.actor.training_backend == "megatron":
        cfg.actor = validate_megatron_cfg(cfg.actor)
        cfg.actor = validate_model_cfg_by_hf_config(
            cfg.actor, actor_hf_path, hf_config=actor_hf_config
        )
        # TODO. Need actually pad padded_vocab_size.
        assert (
            cfg.actor.model.padded_vocab_size
            % cfg.actor.model.tensor_model_parallel_size
            == 0
        ), (
            f"padded_vocab_size ({cfg.actor.model.padded_vocab_size}) must be divisible by tensor_model_parallel_size ({cfg.actor.model.tensor_model_parallel_size})"
        )
    elif cfg.actor.training_backend == "fsdp":
        component_placement = HybridComponentPlacement(cfg, Cluster())
        actor_world_size = component_placement.get_world_size("actor")
        assert (
            cfg.actor.global_batch_size
            % (cfg.actor.micro_batch_size * actor_world_size)
            == 0
        ), (
            f"actor.global_batch_size ({cfg.actor.global_batch_size}) must be divisible by (actor.micro_batch_size ({cfg.actor.micro_batch_size}) * actor_world_size ({actor_world_size}))"
        )
        cfg.actor = validate_fsdp_cfg(cfg.actor)

    if cfg.get("critic", None) is not None:
        if cfg.critic.use_critic_model and cfg.critic.training_backend == "megatron":
            from transformers import AutoConfig

            critic_hf_config = AutoConfig.from_pretrained(
                cfg.rollout.model.model_path, trust_remote_code=True
            )
            _resolve_megatron_model_type(cfg.critic.model, critic_hf_config)
            cfg.critic = validate_megatron_cfg(cfg.critic)
            cfg.critic = validate_model_cfg_by_hf_config(
                cfg.critic, cfg.rollout.model.model_path, hf_config=critic_hf_config
            )
        elif cfg.critic.use_critic_model and cfg.critic.training_backend == "fsdp":
            cfg.critic = validate_fsdp_cfg(cfg.critic)

    if cfg.runner.task_type == "reasoning":
        cfg = validate_searchr1_cfg(cfg)

    cfg = validate_async_agent_cfg(cfg)
    if cfg.runner.task_type != "embodied":
        cfg = validate_session_server_cfg(cfg)
    return cfg


def build_config(cls, cfg):
    if not isinstance(cfg, (dict, DictConfig)):
        cfg = asdict(cfg)

    kwargs = {}
    for f in dataclasses.fields(cls):
        if f.name in cfg:
            kwargs[f.name] = cfg.get(f.name)

    return cls(**kwargs)


def build_transformer_config(cfg) -> "TransformerConfig":
    """
    Builds the megatron core transformer config for the model.
    For attributes in the RLinf model config that are the same
    as the megatron core TransformerConfig, we will use the value from the RLinf model config.
    For attributes in TransformerConfig that are not in the RLinf model config, we add custom logic.
    """
    from megatron.core.transformer.transformer_config import TransformerConfig
    from megatron.core.utils import (
        init_method_normal,
        scaled_init_method_normal,
    )

    # get model parallel configs
    model_parallel_config = _build_model_parallel_config(cfg)

    # create a dictionary copy of the model config
    cfg = OmegaConf.to_container(cfg, resolve=True)

    # create a dict to store the transformer config arguments
    transformer_config_dict = {}

    num_layers = cfg.get("num_layers", 1)
    if num_layers % cfg.get("pipeline_model_parallel_size", 1) != 0:
        raise ValueError(
            f"num_layers ({cfg.num_layers}) should be divisible by "
            f"pipeline_model_parallel_size ({cfg.get('pipeline_model_parallel_size', 1)})"
        )

    add_bias_linear = cfg.get("add_bias_linear", True)
    add_qkv_bias = cfg.get("add_qkv_bias", False)

    activation = cfg.get("activation", "gelu")
    gated_linear_unit = activation.endswith("glu")
    # TODO: need to check which activation functions are supported in mcore
    activation_func = activation_to_func(
        activation, openai_gelu=cfg.get("openai_gelu", False)
    )

    normalization = cfg.get("normalization", "layernorm").lower()
    layernorm_zero_centered_gamma = cfg.get(
        "normalization", "layernorm"
    ) == "layernorm1p" or cfg.get("layernorm_zero_centered_gamma", False)
    if normalization == "layernorm":
        normalization = "LayerNorm"
    elif normalization == "rmsnorm":
        normalization = "RMSNorm"
    elif normalization == "layernorm1p":
        normalization = "LayerNorm"
        layernorm_zero_centered_gamma = True
    else:
        logging.warning(
            f"The normalization type: {normalization} might not be supported in megatron core."
            f"Supported types are LayerNorm and RMSNorm."
        )

    tp_comm_overlap = cfg.get("tp_comm_overlap", False)

    if not cfg.get("fp8", False):
        fp8 = None
    elif cfg.get("fp8_e4m3", False):
        fp8 = "e4m3"
    elif cfg.get("fp8_hybrid", False):
        fp8 = "hybrid"
    else:
        raise ValueError(
            "fp8 enabled but fp8_format (fp8_e4m3 | fp8_hybrid) is not set."
        )

    init_method_std = cfg.get("init_method_std", 0.02)
    # default used in mcore
    init_method = init_method_normal(init_method_std)

    output_layer_init_method = init_method

    use_scaled_init_method = cfg.get("use_scaled_init_method", True)
    if use_scaled_init_method:
        output_layer_init_method = scaled_init_method_normal(
            init_method_std, num_layers=num_layers
        )

    attention_softmax_in_fp32 = cfg.get("attention_softmax_in_fp32", True)
    apply_query_key_layer_scaling = cfg.get("apply_query_key_layer_scaling", False)

    rotary_interleaved = cfg.get("rotary_interleaved", False)

    if apply_query_key_layer_scaling:
        if model_parallel_config.fp16:
            os.environ["NVTE_APPLY_QK_LAYER_SCALING"] = "1"
        else:
            logging.warning(
                "apply_query_key_layer_scaling is only enabled when using FP16, setting it to False "
                "and setting NVTE_APPLY_QK_LAYER_SCALING=0"
            )
            os.environ["NVTE_APPLY_QK_LAYER_SCALING"] = "0"
            apply_query_key_layer_scaling = False

    if apply_query_key_layer_scaling:
        attention_softmax_in_fp32 = True

    bias_activation_fusion = cfg.get("bias_activation_fusion", True)

    bias_dropout_fusion = cfg.get("bias_dropout_fusion", True)

    apply_rope_fusion = cfg.get("apply_rope_fusion", False)

    # TODO: need to check if recompute APIs are matching up properly
    recompute_granularity = cfg.get("recompute_granularity", None)
    recompute_method = cfg.get("recompute_method", None)
    recompute_num_layers = cfg.get("recompute_num_layers", None)

    tp_only_amax_red = cfg.get("tp_only_amax_red", False)

    if cfg.get("enable_cuda_graph", False):
        if importlib.util.find_spec("transformer_engine") is None:
            raise ImportError(
                "Can not import transformer_engine, which is required for cudagraphs."
            )
        assert cfg.get("use_te_rng_tracker", False), (
            "Transformer engine's RNG tracker is required for cudagraphs, this can be enabled with \
            'use_te_rng_tracker=True'."
        )

    # any configs that are not in the RLinf model config will be added here
    config_mapping = {
        "apply_query_key_layer_scaling": apply_query_key_layer_scaling,
        "apply_residual_connection_post_layernorm": False,  # we don't use this in NeMo
        "add_bias_linear": add_bias_linear,
        "add_qkv_bias": add_qkv_bias,
        "gated_linear_unit": gated_linear_unit,
        "activation_func": activation_func,
        "normalization": normalization,
        "layernorm_zero_centered_gamma": layernorm_zero_centered_gamma,
        "init_method": init_method,
        "output_layer_init_method": output_layer_init_method,
        "attention_softmax_in_fp32": attention_softmax_in_fp32,
        "bias_activation_fusion": bias_activation_fusion,
        "bias_dropout_fusion": bias_dropout_fusion,
        "apply_rope_fusion": apply_rope_fusion,
        "recompute_granularity": recompute_granularity,
        "recompute_method": recompute_method,
        "recompute_num_layers": recompute_num_layers,
        "distribute_saved_activations": False,  # not currently used in NeMo
        "fp8": fp8,
        "tp_comm_overlap": tp_comm_overlap,
        "rotary_interleaved": rotary_interleaved,
        "deallocate_pipeline_outputs": False,
        "tp_only_amax_red": tp_only_amax_red,
        "qk_layernorm": cfg.get("qk_layernorm", False),
        "kv_channels": cfg.get("head_dim", None),
        # MoE related
        "num_moe_experts": cfg.get("num_moe_experts", None),
        "moe_ffn_hidden_size": cfg.get("moe_ffn_hidden_size", None),
        # now the sequential mlp should ffn hidden size == moe_ffn_hidden_size
        "ffn_hidden_size": cfg.get("moe_ffn_hidden_size", None)
        or cfg.get("ffn_hidden_size", None),
        "moe_router_load_balancing_type": cfg.get(
            "moe_router_load_balancing_type", "aux_loss"
        ),
        "moe_router_topk": cfg.get("moe_router_topk", 2),
        "moe_grouped_gemm": cfg.get("moe_grouped_gemm", False),
        "moe_aux_loss_coeff": cfg.get(
            "moe_aux_loss_coeff", 0
        ),  # 1e-2 would be a good start value for load balance loss.
        "moe_z_loss_coeff": cfg.get(
            "moe_z_loss_coeff", None
        ),  # 1e-3 would be a good start value for z-loss
        "moe_input_jitter_eps": cfg.get("moe_input_jitter_eps", None),
        "moe_token_dropping": cfg.get("moe_token_dropping", False),
        "enable_cuda_graph": cfg.get("enable_cuda_graph", False),
    }

    if "attention_backend" in cfg and cfg.get("attention_backend") is not None:
        raise ValueError(
            "Configure Megatron attention_backend under "
            "model.mcore_customization_config.attention_backend instead of "
            "top-level model.attention_backend."
        )

    valid_transformer_fields = {
        field.name for field in dataclasses.fields(TransformerConfig)
    }
    # populate the transformer config dict
    for field in dataclasses.fields(TransformerConfig):
        # config mapping has second highest priority
        if field.name in config_mapping:
            transformer_config_dict[field.name] = config_mapping[field.name]
        # then config
        elif field.name in cfg:
            transformer_config_dict[field.name] = cfg[field.name]
        # then model parallel config
        elif field in dataclasses.fields(model_parallel_config):
            transformer_config_dict[field.name] = getattr(
                model_parallel_config, field.name
            )

    # Apply TransformerConfig fields from mcore_customization_config before
    # construction so __post_init__ checks run, while still allowing
    # subclass/provider-specific fields (validated against provider on mbridge).
    extra_custom_fields: dict[str, Any] = {}
    mcore_customization_config_dict = cfg.get("mcore_customization_config", None)
    if mcore_customization_config_dict is not None:
        if not isinstance(mcore_customization_config_dict, (dict, DictConfig)):
            raise ValueError(
                "mcore_customization_config must be a mapping, "
                f"got {type(mcore_customization_config_dict).__name__}."
            )
        for key, value in mcore_customization_config_dict.items():
            if key in valid_transformer_fields:
                transformer_config_dict[key] = value
            else:
                extra_custom_fields[key] = value

    if isinstance(transformer_config_dict.get("attention_backend"), str):
        from megatron.core.transformer.enums import AttnBackend

        backend = transformer_config_dict["attention_backend"]
        try:
            transformer_config_dict["attention_backend"] = AttnBackend[backend]
        except KeyError as error:
            valid = ", ".join(AttnBackend.__members__)
            raise ValueError(
                f"Unknown Megatron attention backend {backend!r}; expected one of: {valid}."
            ) from error

    transformer_config = TransformerConfig(**transformer_config_dict)
    for key, value in extra_custom_fields.items():
        setattr(transformer_config, key, value)
    return transformer_config


def _build_model_parallel_config(cfg: DictConfig) -> "ModelParallelConfig":
    """
    For attributes in the RLinf model config that are the same as the
    megatron core ModelParallelConfig we will use the value from the RLinf config.
    For attributes in ModelParallelConfig that are not in the RLinf model config, we add custom logic.
    """
    from megatron.core.model_parallel_config import ModelParallelConfig
    from megatron.training.global_vars import get_timers
    # cfg = OmegaConf.to_container(cfg, resolve=True)

    # dtype used in p2p communication
    if cfg.get("precision", None) is None:
        raise f"precision not found in {cfg}."
    torch_dtype = torch_dtype_from_precision(cfg.precision)
    params_dtype = (
        torch_dtype if torch_dtype in [torch.bfloat16, torch.float16] else torch.float32
    )
    pipeline_dtype = cfg.get("pipeline_dtype", params_dtype)
    autocast_dtype = cfg.get("autocast_dtype", params_dtype)

    timers = get_timers()
    # maps NeMo model configs to ModelParallelConfig from megatron core
    config_mapping = {
        "perform_initialization": True,  # initailize weights when constructing the module
        "fp16": torch_dtype == torch.float16,
        "bf16": torch_dtype == torch.bfloat16,
        "params_dtype": params_dtype,
        "timers": timers,
        "async_tensor_model_parallel_allreduce": False,  # Deprecated in megatron
        "pipeline_dtype": pipeline_dtype,
        "grad_scale_func": None,
        "enable_autocast": False,  # torch_dtype in [torch.bfloat16, torch.float16],
        "autocast_dtype": autocast_dtype,
        "num_microbatches_with_partial_activation_checkpoints": cfg.get(
            "num_microbatches_with_partial_activation_checkpoints", None
        ),
        "batch_p2p_sync": True,  # call torch.cuda.synchronize() after batch isend/rcv
        "use_ring_exchange_p2p": False,
        "deallocate_pipeline_outputs": False,
        "no_sync_func": None,  # set dynamically during training
        "grad_sync_func": None,  # set dynamically during training
        "param_sync_func": None,  # set dynamically during training
        "tp_comm_overlap": cfg.get("tp_comm_overlap", False),
        "tp_comm_bootstrap_backend": cfg.get("tp_comm_bootstrap_backend", "nccl"),
    }

    # instantitate ModelParallelConfig from this dict
    mp_config_dict = {}

    for field in dataclasses.fields(ModelParallelConfig):
        # model config has priority
        if field.name in cfg:
            mp_config_dict[field.name] = cfg[field.name]
        # then config_mapping
        elif field.name in config_mapping:
            mp_config_dict[field.name] = config_mapping[field.name]

    model_parallel_config = ModelParallelConfig(**mp_config_dict)

    return model_parallel_config
