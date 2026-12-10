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

import copy
import os
from dataclasses import dataclass
from typing import Callable, Optional

from omegaconf import DictConfig, open_dict

from rlinf.config import (
    DIFFUSION_MODELS,
    EMBODIED_MODEL,
    MODEL_OBS_CONTRACT,
    ObsContract,
    SupportedModel,
    torch_dtype_from_precision,
)
from rlinf.scheduler import Worker
from rlinf.utils.logging import get_logger

ModelBuilder = Callable[[DictConfig, Optional[object]], object]
ModelEnvCfgValidator = Callable[[DictConfig, str, DictConfig], None]
_MODEL_REGISTRY: dict[str, ModelBuilder] = {}
_MODEL_ENV_CFG_VALIDATORS: dict[str, ModelEnvCfgValidator] = {}

_LOCAL_FILE_SUFFIXES = (
    ".pt",
    ".pth",
    ".ckpt",
    ".safetensors",
    ".bin",
    ".yaml",
    ".yml",
    ".json",
    ".onnx",
)


def is_hf_repo_id(path: str) -> bool:
    """Return whether ``path`` is a Hugging Face Hub ``owner/repo`` ID.

    Validates syntax with ``huggingface_hub.utils.validate_repo_id`` while
    excluding existing local paths, single-segment names, and checkpoint file
    paths.

    Args:
        path: Candidate local path or Hugging Face repository identifier.

    Returns:
        ``True`` if ``path`` should be resolved from the Hugging Face Hub.
    """
    if not path or "/" not in path or os.path.exists(os.path.expanduser(path)):
        return False
    if path.lower().endswith(_LOCAL_FILE_SUFFIXES):
        return False

    from huggingface_hub.utils import HFValidationError, validate_repo_id

    try:
        validate_repo_id(path)
    except HFValidationError:
        return False
    return True


def resolve_model_path(path: str) -> str:
    """Resolve a local path or Hugging Face Hub repo ID to a local directory.

    Local paths are returned unchanged. A Hugging Face Hub ``owner/repo`` ID
    that does not exist on disk is fetched into the local Hugging Face cache
    via ``huggingface_hub.snapshot_download``.

    Args:
        path: Local checkpoint path or Hugging Face ``owner/repo`` identifier.

    Returns:
        Local path ready for model, adapter, and asset loaders.
    """
    if not is_hf_repo_id(path):
        return path

    from huggingface_hub import snapshot_download

    get_logger().info(
        f"Resolving Hugging Face model repo '{path}' via local cache / snapshot_download."
    )
    try:
        return snapshot_download(repo_id=path)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to resolve Hugging Face repo '{path}': expected a reachable "
            "Hugging Face repo ID or an existing local checkpoint path. "
            "Check network access, set HF_ENDPOINT (for mirrors) or HF_TOKEN "
            "(for gated repos), or pass a local directory."
        ) from exc


def register_model(
    model_type: str,
    model_builder: ModelBuilder,
    category: str = "embodied",
    force: bool = False,
    obs_contract: ObsContract = ObsContract.STATE,
    validate_env_cfg: Optional[ModelEnvCfgValidator] = None,
):
    """Register a model builder (and optional per-env config validator) for cfg.model_type.

    ``obs_contract`` declares the observation shape the policy consumes at its
    training entry point, so config validation can match a policy to an
    algorithm without instantiating the model.
    """
    if not model_type:
        raise ValueError("model_type must be a non-empty string.")
    if not callable(model_builder):
        raise TypeError("model_builder must be callable.")
    if validate_env_cfg is not None and not callable(validate_env_cfg):
        raise TypeError("validate_env_cfg must be callable.")
    if not force and model_type in _MODEL_REGISTRY:
        raise ValueError(
            f"Model type `{model_type}` is already registered. "
            "Set force=True to override it."
        )
    _MODEL_REGISTRY[model_type] = model_builder
    if validate_env_cfg is not None:
        _MODEL_ENV_CFG_VALIDATORS[model_type] = validate_env_cfg
    elif force:
        _MODEL_ENV_CFG_VALIDATORS.pop(model_type, None)
    SupportedModel.register(model_type, force=force)
    model_kind = SupportedModel(model_type)
    if category == "embodied":
        EMBODIED_MODEL.add(model_kind)
    elif category == "diffusion":
        DIFFUSION_MODELS.add(model_kind)
    MODEL_OBS_CONTRACT[model_kind] = obs_contract


def validate_model_env_cfg(
    model_cfg: DictConfig, env_name: str, env_model_cfg: DictConfig
) -> None:
    """Validate one ``model.envs.<env_name>`` entry through the model's registered hook."""
    model_type = str(model_cfg.model_type)
    validator = _MODEL_ENV_CFG_VALIDATORS.get(model_type)
    if validator is None:
        supported = sorted(_MODEL_ENV_CFG_VALIDATORS)
        raise ValueError(
            f"model.envs is not supported by model_type={model_type!r}; "
            f"models supporting model.envs: {supported}."
        )
    validator(model_cfg, env_name, env_model_cfg)


def _register_builtin_models():
    def _build_openvla(cfg: DictConfig, torch_dtype):
        from rlinf.models.embodiment.openvla import get_model

        return get_model(cfg, torch_dtype)

    def _build_openvla_oft(cfg: DictConfig, torch_dtype):
        from rlinf.models.embodiment.openvla_oft import get_model

        return get_model(cfg, torch_dtype)

    def _build_molmoact2(cfg: DictConfig, torch_dtype):
        from rlinf.models.embodiment.molmoact2 import get_model

        return get_model(cfg, torch_dtype)

    def _build_openpi(cfg: DictConfig, torch_dtype):
        from rlinf.models.embodiment.openpi import get_model

        return get_model(cfg, torch_dtype)

    def _validate_openpi_env_cfg(
        model_cfg: DictConfig, env_name: str, env_model_cfg: DictConfig
    ) -> None:
        from rlinf.models.embodiment.openpi import validate_env_cfg

        validate_env_cfg(model_cfg, env_name, env_model_cfg)

    def _build_psi0(cfg: DictConfig, torch_dtype):
        from rlinf.models.embodiment.psi0 import get_model

        return get_model(cfg, torch_dtype)

    def _build_pi0_fast(cfg: DictConfig, torch_dtype):
        from rlinf.models.embodiment.pi0_fast import get_model

        return get_model(cfg, torch_dtype)

    def _build_dexbotic_pi(cfg: DictConfig, torch_dtype):
        from rlinf.models.embodiment.dexbotic_pi import get_model

        return get_model(cfg, torch_dtype)

    def _build_dexbotic_dm0(cfg: DictConfig, torch_dtype):
        from rlinf.models.embodiment.dexbotic_dm0 import get_model

        return get_model(cfg, torch_dtype)

    def _build_mlp_policy(cfg: DictConfig, torch_dtype):
        from rlinf.models.embodiment.mlp_policy import get_model

        return get_model(cfg, torch_dtype)

    def _build_rlt_mlp_policy(cfg: DictConfig, torch_dtype):
        from rlinf.models.embodiment.mlp_policy import get_model

        return get_model(cfg, torch_dtype)

    def _build_rlt_td3_mlp_policy(cfg: DictConfig, torch_dtype):
        from rlinf.models.embodiment.mlp_policy import get_model

        return get_model(cfg, torch_dtype)

    def _build_prefix_policy(cfg: DictConfig, torch_dtype):
        from rlinf.models.embodiment.mlp_policy.prefix_mlp_policy import get_model

        return get_model(cfg, torch_dtype)

    def _build_gr00t(cfg: DictConfig, torch_dtype):
        from rlinf.models.embodiment.gr00t import get_model

        return get_model(cfg, torch_dtype)

    def _build_cnn_policy(cfg: DictConfig, torch_dtype):
        from rlinf.models.embodiment.cnn_policy import get_model

        return get_model(cfg, torch_dtype)

    def _build_flow_policy(cfg: DictConfig, torch_dtype):
        from rlinf.models.embodiment.flow_policy import get_model

        return get_model(cfg, torch_dtype)

    def _build_lingbotvla(cfg: DictConfig, torch_dtype):
        from rlinf.models.embodiment.lingbotvla import get_model

        return get_model(cfg, torch_dtype)

    def _build_lingbotvlav2(cfg: DictConfig, torch_dtype):
        from rlinf.models.embodiment.lingbotvlav2 import get_model

        return get_model(cfg, torch_dtype)

    def _build_abot_m0(cfg: DictConfig, torch_dtype):
        from rlinf.models.embodiment.abot_m0 import get_model

        return get_model(cfg, torch_dtype)

    def _build_starvla(cfg: DictConfig, torch_dtype):
        from rlinf.models.embodiment.starvla import get_model

        return get_model(cfg, torch_dtype)

    def _build_dreamzero(cfg: DictConfig, torch_dtype):
        from rlinf.models.embodiment.dreamzero import get_model

        return get_model(cfg, torch_dtype)

    def _build_fastwam(cfg: DictConfig, torch_dtype):
        from rlinf.models.embodiment.fastwam import get_model

        return get_model(cfg, torch_dtype)

    def _build_cosmos3(cfg: DictConfig, torch_dtype):
        from rlinf.models.embodiment.cosmos3 import get_model

        return get_model(cfg, torch_dtype)

    def _build_openwam(cfg: DictConfig, torch_dtype):
        from rlinf.models.embodiment.openwam import get_model

        return get_model(cfg, torch_dtype)

    def _build_gr00t_n1d6(cfg: DictConfig, torch_dtype):
        from rlinf.models.embodiment.gr00t import get_model

        return get_model(cfg, torch_dtype)

    def _build_gr00t_n1d7(cfg: DictConfig, torch_dtype):
        from rlinf.models.embodiment.gr00t import get_model

        return get_model(cfg, torch_dtype)

    def _build_evo1(cfg: DictConfig, torch_dtype):
        from rlinf.models.embodiment.evo1 import get_model

        return get_model(cfg, torch_dtype)

    def _build_openpi_cfg(cfg: DictConfig, torch_dtype):
        from rlinf.models.embodiment.openpi_cfg import get_model

        return get_model(cfg, torch_dtype)

    def _build_recap_value_model(cfg: DictConfig, torch_dtype):
        from rlinf.models.embodiment.value_model.recap import get_model

        return get_model(cfg, torch_dtype)

    def _build_steam_value_model(cfg: DictConfig, torch_dtype):
        from rlinf.models.embodiment.value_model.steam import get_model

        return get_model(cfg, torch_dtype)

    def _build_supermimic(cfg: DictConfig, torch_dtype):
        from rlinf.models.embodiment.supermimic import get_model

        return get_model(cfg, torch_dtype)

    def _build_sd3(cfg: DictConfig, torch_dtype):
        from rlinf.models.diffusion.sd3 import get_model

        return get_model(cfg, torch_dtype)

    def _build_wan22_ti2v_5b(cfg: DictConfig, torch_dtype):
        from rlinf.models.diffusion.wan import get_model

        return get_model(cfg, torch_dtype)

    register_model(
        SupportedModel.OPENVLA.value,
        _build_openvla,
        category="embodied",
        force=True,
    )
    register_model(
        SupportedModel.OPENVLA_OFT.value,
        _build_openvla_oft,
        category="embodied",
        force=True,
    )
    register_model(
        SupportedModel.MOLMOACT2.value,
        _build_molmoact2,
        category="embodied",
        force=True,
    )
    register_model(
        SupportedModel.OPENPI.value,
        _build_openpi,
        category="embodied",
        force=True,
        validate_env_cfg=_validate_openpi_env_cfg,
    )
    register_model(
        SupportedModel.PSI0.value,
        _build_psi0,
        category="embodied",
        force=True,
    )
    register_model(
        SupportedModel.PI0_FAST.value,
        _build_pi0_fast,
        category="embodied",
        force=True,
    )
    register_model(
        SupportedModel.DEXBOTIC_PI.value,
        _build_dexbotic_pi,
        category="embodied",
        force=True,
    )
    register_model(
        SupportedModel.DEXBOTIC_DM0.value,
        _build_dexbotic_dm0,
        category="embodied",
        force=True,
    )
    register_model(
        SupportedModel.MLP_POLICY.value,
        _build_mlp_policy,
        category="embodied",
        force=True,
    )
    register_model(
        SupportedModel.RLT_MLP_POLICY.value,
        _build_rlt_mlp_policy,
        category="embodied",
        force=True,
    )
    register_model(
        SupportedModel.RLT_TD3_MLP_POLICY.value,
        _build_rlt_td3_mlp_policy,
        category="embodied",
        force=True,
    )
    register_model(
        SupportedModel.PREFIX_POLICY.value,
        _build_prefix_policy,
        category="embodied",
        force=True,
        obs_contract=ObsContract.PREFIX,
    )
    register_model(
        SupportedModel.GR00T.value,
        _build_gr00t,
        category="embodied",
        force=True,
    )
    register_model(
        SupportedModel.CNN_POLICY.value,
        _build_cnn_policy,
        category="embodied",
        force=True,
    )
    register_model(
        SupportedModel.FLOW_POLICY.value,
        _build_flow_policy,
        category="embodied",
        force=True,
    )
    register_model(
        SupportedModel.LINGBOTVLA.value,
        _build_lingbotvla,
        category="embodied",
        force=True,
    )
    register_model(
        SupportedModel.LINGBOTVLAV2.value,
        _build_lingbotvlav2,
        category="embodied",
        force=True,
    )
    register_model(
        SupportedModel.ABOT_M0.value,
        _build_abot_m0,
        category="embodied",
        force=True,
    )
    register_model(
        SupportedModel.STARVLA.value,
        _build_starvla,
        category="embodied",
        force=True,
    )
    register_model(
        SupportedModel.DREAMZERO.value,
        _build_dreamzero,
        category="embodied",
        force=True,
    )
    register_model(
        SupportedModel.FASTWAM.value,
        _build_fastwam,
        category="embodied",
        force=True,
    )
    register_model(
        SupportedModel.COSMOS3.value,
        _build_cosmos3,
        category="embodied",
        force=True,
    )
    register_model(
        SupportedModel.OPENWAM.value,
        _build_openwam,
        category="embodied",
        force=True,
    )
    register_model(
        SupportedModel.CFG_MODEL.value,
        _build_openpi_cfg,
        category="embodied",
        force=True,
    )
    register_model(
        SupportedModel.RECAP_VALUE_MODEL.value,
        _build_recap_value_model,
        category="embodied",
        force=True,
    )
    register_model(
        SupportedModel.STEAM_VALUE_MODEL.value,
        _build_steam_value_model,
        category="embodied",
        force=True,
    )
    register_model(
        SupportedModel.SD3.value,
        _build_sd3,
        category="diffusion",
        force=True,
    )
    register_model(
        SupportedModel.WAN22_TI2V_5B.value,
        _build_wan22_ti2v_5b,
        category="diffusion",
        force=True,
    )
    register_model(
        SupportedModel.GR00T_N1D6.value,
        _build_gr00t_n1d6,
        category="embodied",
        force=True,
    )
    register_model(
        SupportedModel.GR00T_N1D7.value,
        _build_gr00t_n1d7,
        category="embodied",
        force=True,
    )
    register_model(
        SupportedModel.EVO1.value,
        _build_evo1,
        category="embodied",
        force=True,
    )
    register_model(
        SupportedModel.SUPERMIMIC.value,
        _build_supermimic,
        category="embodied",
        force=True,
    )


_register_builtin_models()


@dataclass(frozen=True)
class LoraScope:
    """Model-owned PEFT LoRA target specification for ``lora_target_scope``."""

    target_modules: str | list[str]
    exclude_modules: str | list[str] | None = None
    inject_in_place: bool = True
    freeze_fn: Callable[[object], None] | None = None


def _align_injected_lora_dtypes(model) -> None:
    """Cast each injected PEFT adapter's parameters to match its base layer."""
    from peft.tuners.lora import LoraLayer

    for module in model.modules():
        if not isinstance(module, LoraLayer):
            continue
        base_layer = module.get_base_layer()
        base_weight = getattr(base_layer, "weight", None)
        if base_weight is None:
            continue
        target_dtype = base_weight.dtype
        for name, param in module.named_parameters(recurse=True):
            if "lora_" in name and param.dtype != target_dtype:
                param.data = param.data.to(dtype=target_dtype)


def merge_model_lora(model, *, freeze: bool = False):
    """Merge and unload PEFT LoRA adapters from a wrapped or in-place model.

    Supports both ``PeftModel`` wrappers and models modified in place with
    ``peft.inject_adapter_in_model``.

    Args:
        model: Model carrying one or more PEFT LoRA adapters.
        freeze: When ``True``, freeze all parameters and switch to ``eval()``.

    Returns:
        Model with LoRA weights folded into base layers and adapter modules
        removed.
    """
    from peft import PeftModel
    from peft.tuners.lora import LoraLayer

    if isinstance(model, PeftModel):
        merged = model.merge_and_unload(safe_merge=True)
    else:
        targets: list[tuple[object, str, LoraLayer]] = []
        for parent in model.modules():
            for child_name, child in list(parent.named_children()):
                if isinstance(child, LoraLayer):
                    targets.append((parent, child_name, child))
        if not targets:
            raise ValueError(
                "Expected a PEFT adapter or injected LoraLayer to merge, "
                f"but found none on {type(model).__name__}."
            )
        for parent, child_name, child in targets:
            child.merge(safe_merge=True)
            setattr(parent, child_name, child.get_base_layer())
        merged = model

    if freeze:
        merged.requires_grad_(False)
        merged.eval()
    return merged


def merge_lora(model, path: str, scale: float):
    """Fold a saved LoRA adapter, scaled by ``scale``, into ``model``'s weights.

    Each adapted weight becomes ``W + scale * (lora_alpha / r) * B @ A``. The
    returned model has no adapter modules, so a trainable LoRA can be added on
    top as for any base model.

    Args:
        model: The base model the adapter was trained on.
        path: Directory of the adapter, as written by ``save_pretrained``.
        scale: Fraction of the adapter's update to merge.

    Returns:
        ``model`` with the scaled update merged into its weights, each
        parameter as trainable as it was before.
    """
    from peft import PeftModel
    from peft.tuners.lora import LoraLayer

    # Loading an adapter for inference freezes every parameter of the model.
    trainable = {name: param.requires_grad for name, param in model.named_parameters()}
    peft_model = PeftModel.from_pretrained(model, path)
    # Every LoRA layer type, embeddings included, merges through its scaling.
    for module in peft_model.modules():
        if isinstance(module, LoraLayer):
            for adapter in module.scaling:
                module.scaling[adapter] *= scale
    merged = peft_model.merge_and_unload()
    for name, param in merged.named_parameters():
        param.requires_grad_(trainable[name])
    return merged


def get_model(cfg: DictConfig):
    model_type = str(cfg.model_type)
    model_builder = _MODEL_REGISTRY.get(model_type)
    if model_builder is None:
        return None

    model_cfg = cfg
    raw_model_path = cfg.get("model_path", None)
    if isinstance(raw_model_path, str):
        resolved_model_path = resolve_model_path(raw_model_path)
        if resolved_model_path != raw_model_path:
            model_cfg = copy.deepcopy(cfg)
            with open_dict(model_cfg):
                model_cfg.model_path = resolved_model_path

    torch_dtype = torch_dtype_from_precision(model_cfg.precision)
    model = model_builder(model_cfg, torch_dtype)

    if (
        Worker.torch_platform is not None
        and Worker.torch_platform.is_available()
        and model_cfg.get("load_to_device", True)
    ):
        model = model.to(Worker.torch_device_type)

    for adapter in model_cfg.get("merged_loras", None) or []:
        model = merge_lora(
            model, resolve_model_path(adapter.path), adapter.get("scale", 1.0)
        )

    merge_lora_for_eval = bool(model_cfg.get("merge_lora_for_eval", False))
    if merge_lora_for_eval and not model_cfg.is_lora:
        raise ValueError(
            "Expected is_lora=True when merge_lora_for_eval=True, got is_lora=False."
        )

    if model_cfg.is_lora:
        from peft import (
            LoraConfig,
            PeftModel,
            get_peft_model,
            inject_adapter_in_model,
        )

        if not hasattr(model_cfg, "lora_path") or model_cfg.lora_path is None:
            target_scope = model_cfg.get("lora_target_scope")
            lora_scope: LoraScope | None = None
            if target_scope is None:
                target_modules: str | list[str] = [
                    "proj",
                    "qkv",
                    "fc1",
                    "fc2",  # vision
                    "q",
                    "kv",
                    "fc3",
                    "out_proj",  # project
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "o_proj",
                    "gate_proj",
                    "up_proj",
                    "down_proj",
                    "lm_head",  # llm
                ]
            else:
                normalized_scope = str(target_scope).lower().replace("-", "_")
                if normalized_scope == "all_linear":
                    lora_scope = LoraScope(
                        target_modules="all-linear",
                        inject_in_place=True,
                    )
                else:
                    resolver = getattr(model, "resolve_lora_scope", None)
                    if resolver is None:
                        raise ValueError(
                            f"Unsupported lora_target_scope: {target_scope!r}"
                        )
                    lora_scope = resolver(normalized_scope)

            if lora_scope is not None:
                lora_config = LoraConfig(
                    r=model_cfg.lora_rank,
                    lora_alpha=model_cfg.lora_rank,
                    lora_dropout=0.0,
                    target_modules=lora_scope.target_modules,
                    exclude_modules=lora_scope.exclude_modules,
                    init_lora_weights="gaussian",
                )
                if lora_scope.freeze_fn is not None:
                    lora_scope.freeze_fn(model)
                    preserved_trainable = {
                        name
                        for name, param in model.named_parameters()
                        if param.requires_grad
                    }
                else:
                    preserved_trainable = set()
                    if lora_scope.inject_in_place:
                        for param in model.parameters():
                            param.requires_grad_(False)
                if lora_scope.inject_in_place:
                    model = inject_adapter_in_model(lora_config, model)
                    if preserved_trainable:
                        for name, param in model.named_parameters():
                            if name in preserved_trainable:
                                param.requires_grad_(True)
                    _align_injected_lora_dtypes(model)
                else:
                    model = get_peft_model(model, lora_config)
            else:
                lora_config = LoraConfig(
                    r=model_cfg.lora_rank,
                    lora_alpha=model_cfg.lora_rank,
                    lora_dropout=0.0,
                    target_modules=target_modules,
                    init_lora_weights="gaussian",
                )
                if SupportedModel(model_type) == SupportedModel.CFG_MODEL:
                    module_to_lora = model.paligemma_with_expert.paligemma
                    module_to_lora = get_peft_model(module_to_lora, lora_config)
                    tag_vlm_subtree(model, False)
                    tag_vlm_subtree(module_to_lora, True)
                    model.paligemma_with_expert.paligemma = module_to_lora
                else:
                    model = get_peft_model(model, lora_config)
        else:
            lora_path = resolve_model_path(model_cfg.lora_path)
            model = PeftModel.from_pretrained(model, lora_path, is_trainable=True)
            if merge_lora_for_eval:
                model = merge_model_lora(model, freeze=True)

        if hasattr(model, "value_head") and not (
            merge_lora_for_eval and getattr(model_cfg, "lora_path", None) is not None
        ):
            for param in model.value_head.parameters():
                param.requires_grad = True

    return model


def tag_vlm_subtree(model, is_vlm: bool):
    for n, m in model.named_modules():
        setattr(m, "_to_lora", is_vlm)
