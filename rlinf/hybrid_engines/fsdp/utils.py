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

# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import functools
import math
import os
import threading
import warnings
from collections import deque
from contextlib import nullcontext
from enum import Enum
from importlib import import_module
from typing import Any, Callable, ContextManager, Iterable, Optional, Union

import torch
from accelerate import init_empty_weights
from packaging import version
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.fsdp.wrap import (
    _module_wrap_policy,
    transformer_auto_wrap_policy,
)
from torch.optim import Optimizer
from transformers.trainer_pt_utils import get_module_class_from_name

from rlinf.config import SupportedModel
from rlinf.data.schema.actor_batch import TokenRows
from rlinf.hybrid_engines.fsdp import (
    FSDP,
    BackwardPrefetch,
    CPUOffloadPolicy,
    DTensor,
    FSDPModule,
    MixedPrecisionPolicy,
    ShardingStrategy,
    fully_shard,
)
from rlinf.scheduler import Worker
from rlinf.scheduler.cluster import Cluster, ClusterEnvVar
from rlinf.utils.logging import get_logger


class FSDPVersion(str, Enum):
    FSDP = "fsdp"
    FSDP2 = "fsdp2"


def create_device_mesh(
    world_size: int, sharding_strategy: str = "full_shard"
) -> DeviceMesh:
    """Build the device mesh that FSDP shards or replicates over.

    The default process group is created here rather than left to
    ``init_device_mesh``. When no default group exists, ``init_device_mesh``
    falls back to a bare ``init_process_group()``, which pins the group -- and
    therefore every FSDP collective, since a mesh dimension that spans the whole
    world reuses the default group -- to whatever watchdog timeout the backend
    ships with: 30 minutes for NCCL and Gloo, around 60 for HCCL. All of them are
    shorter than the timeout RLinf applies to its own inter-worker groups, and
    none can be raised from the outside.

    Args:
        world_size (int): Number of ranks participating in FSDP.
        sharding_strategy (str): When ``"no_shard"``, builds a 2-D
            ``(world_size, 1)`` mesh named ``("ddp", "fsdp")`` so FSDP2
            replicates parameters across ranks (DDP) without parameter sharding.

    Returns:
        DeviceMesh: A 1-D ``("fsdp",)`` mesh, or a 2-D ``("ddp", "fsdp")`` mesh
        for ``no_shard``.
    """
    if torch.distributed.is_initialized():
        get_logger().warning(
            "The default process group already exists, so FSDP collectives keep "
            f"the timeout it was created with rather than "
            f"{Cluster.get_full_env_var_name(ClusterEnvVar.TIMEOUT)}."
        )
    else:
        # No backend is passed, so torch still resolves the per-device backend
        # it would have picked on its own; only the timeout changes.
        torch.distributed.init_process_group(timeout=Cluster.get_collective_timeout())
    normalized = str(sharding_strategy).strip().lower().replace("-", "_")
    if normalized == "no_shard":
        return init_device_mesh(
            Worker.torch_device_type,
            mesh_shape=(world_size, 1),
            mesh_dim_names=("ddp", "fsdp"),
        )
    return init_device_mesh(
        Worker.torch_device_type, mesh_shape=(world_size,), mesh_dim_names=["fsdp"]
    )


def gradient_reduction_group(device_mesh: DeviceMesh) -> torch.distributed.ProcessGroup:
    """Return the group a gradient's shards are spread over.

    :func:`get_grad_norm` sums per-rank shard norms over this group, so it has
    to span the sharding dimension and nothing else. Passing ``None`` yields one
    rank's shard norm instead of the gradient's, and under hybrid sharding the
    ``ddp`` dimension holds replicas whose norms would be counted once each.

    Args:
        device_mesh (DeviceMesh): The mesh FSDP was built over.

    Returns:
        torch.distributed.ProcessGroup: The group behind the ``fsdp`` dimension.
    """
    return device_mesh["fsdp"].get_group()


def init_fn(x: torch.nn.Module):
    if not torch.distributed.get_rank() == 0:
        x = x.to_empty(device=Worker.torch_platform.current_device(), recurse=False)
        Worker.torch_platform.empty_cache()
    return x


def get_init_weight_context_manager(use_meta_tensor=True):
    def cpu_init_weights():
        return torch.device("cpu")

    if use_meta_tensor:
        init_context = (
            init_empty_weights
            if torch.distributed.get_rank() != 0
            else cpu_init_weights()
        )
    else:
        init_context = cpu_init_weights
    return init_context


def _normalize_wrap_targets(value):
    if value is None:
        return None
    if isinstance(value, str):
        return [value]
    if isinstance(value, Iterable):
        return list(value)
    return [value]


def _resolve_module_classes_to_wrap(module, module_classes_to_wrap):
    """Resolve short or qualified module class names against the model tree."""
    classes = {
        cls
        for child in module.modules()
        for cls in type(child).__mro__
        if issubclass(cls, torch.nn.Module)
    }
    resolved = set()
    for target in _normalize_wrap_targets(module_classes_to_wrap) or []:
        if not isinstance(target, str):
            raise TypeError("module_classes_to_wrap entries must be class name strings")
        matches = {
            cls
            for cls in classes
            if target in (cls.__name__, f"{cls.__module__}.{cls.__qualname__}")
        }
        if not matches:
            raise ValueError(
                f"Module class selector {target!r} matched no non-root modules"
            )
        if len(matches) > 1:
            raise ValueError(
                f"Ambiguous module class {target!r}; use a qualified class name"
            )
        resolved.update(matches)
    return resolved


def _fsdp2_fully_shard_supports_ignored_params() -> bool:
    """Whether :func:`fully_shard` accepts ``ignored_params`` (PyTorch 2.7+)."""
    try:
        v = torch.__version__.split("+", 1)[0]
        return version.parse(v) >= version.parse("2.7.0")
    except Exception:
        return False


def _collect_ignored_params_for_fsdp2(
    module, ignored_module_classes
) -> set[torch.nn.Parameter]:
    """
    Map ``ignored_module_classes`` (same string convention as ``module_classes_to_wrap``)
    to a set of ``nn.Parameter`` for :func:`fully_shard`'s ``ignored_params``.

    Those parameters stay unsharded (typically replicated on each rank) and are not part of
    FSDP all-gather / reduce-scatter groups — useful for small frozen towers like CLIP ViT.
    """
    if not ignored_module_classes:
        return set()
    resolved = _resolve_module_classes_to_wrap(module, ignored_module_classes)
    if not resolved:
        return set()
    cls_tuple = tuple(resolved)
    out: set[torch.nn.Parameter] = set()
    for sub in module.modules():
        if isinstance(sub, cls_tuple):
            out.update(sub.parameters())
    return out


def _module_has_single_floating_dtype(module: torch.nn.Module) -> bool:
    dtype = None
    for param in module.parameters():
        if not param.is_floating_point():
            continue
        if dtype is None:
            dtype = param.dtype
        elif param.dtype != dtype:
            return False
    return dtype is not None


def _pi0_fast_dtype_auto_wrap_policy(
    module: torch.nn.Module, recurse: bool, nonwrapped_numel: int
) -> bool:
    if recurse:
        return True
    if nonwrapped_numel <= 0:
        return False
    return _module_has_single_floating_dtype(module)


def _default_no_split_module_names(module):
    """Return HF module class names FSDP should wrap as single units."""
    if hasattr(module, "language_model"):
        names = list(getattr(module.language_model, "_no_split_modules", None) or [])
        visual = getattr(module, "visual", None)
        if visual is not None:
            names.extend(getattr(visual, "_no_split_modules", None) or [])
        if names:
            return names

    names = getattr(module, "_no_split_modules", None)
    if names:
        return list(names)
    return None


def get_fsdp_wrap_policy(module, config=None, is_lora=False, model_type=None):
    """
    FSDP wrap policy that handles both standard transformer models and VLA models.

    Args:
        module: The model to wrap
        config: Configuration dictionary for wrap policy
        is_lora: Whether to enable LoRA-specific wrapping

    Returns:
        FSDP auto wrap policy function
    """
    if config is None:
        config = {}

    if config.get("disable", False):
        return None
    wrap_policy_config = config.get("wrap_policy", {}) or {}
    use_custom_wrap_policy = any(
        key in wrap_policy_config
        for key in (
            "transformer_layer_cls_to_wrap",
            "module_classes_to_wrap",
            "no_split_names",
        )
    )

    if use_custom_wrap_policy:
        fsdp_transformer_layer_cls_to_wrap = _normalize_wrap_targets(
            wrap_policy_config.get("transformer_layer_cls_to_wrap")
        )
        module_classes_to_wrap = wrap_policy_config.get("module_classes_to_wrap")
        no_split_names = _normalize_wrap_targets(
            wrap_policy_config.get("no_split_names")
        )

    else:
        default_transformer_cls_names_to_wrap = _default_no_split_module_names(module)

        fsdp_transformer_layer_cls_to_wrap = _normalize_wrap_targets(
            default_transformer_cls_names_to_wrap
        )
        module_classes_to_wrap = None
        no_split_names = getattr(module, "_no_split_names", None)

    # Build policies list
    policies = []

    if (
        SupportedModel(model_type) == SupportedModel.PI0_FAST
        and not use_custom_wrap_policy
    ):
        # PI0-Fast mixes small FP32 embedding/norm parameters with a BF16 backbone.
        # FSDP flat parameters must have one dtype, so split only on dtype-uniform modules.
        policies.append(_pi0_fast_dtype_auto_wrap_policy)

    if SupportedModel(model_type) in [
        SupportedModel.CNN_POLICY,
        SupportedModel.FLOW_POLICY,
    ]:
        from rlinf.models.embodiment.modules.resnet_utils import ResNet10

        resnet_policy = functools.partial(
            _module_wrap_policy, module_classes={ResNet10}
        )
        policies.append(resnet_policy)

    # Add vision transformer policies for OpenVLA models
    if SupportedModel(model_type) in [
        SupportedModel.OPENVLA,
        SupportedModel.OPENVLA_OFT,
    ]:
        from prismatic.extern.hf.modeling_prismatic import PrismaticProjector
        from timm.models.vision_transformer import VisionTransformer

        # Vision transformer policies
        vit_wrap_policy = functools.partial(
            _module_wrap_policy, module_classes={VisionTransformer}
        )
        policies.append(vit_wrap_policy)

        # Prismatic projector policy for VLA models
        # The prismatic package initializes a DistributedOverwatch by default,
        # which initializes accelerate.PartialState, which in turn
        # initializes a torch.distributed process group in gloo.
        # This results in default group being gloo, which does not support CUDA tensors and allreduce average.

        prismatic_fsdp_wrapping_policy = functools.partial(
            _module_wrap_policy,
            module_classes={PrismaticProjector},
        )
        policies.append(prismatic_fsdp_wrapping_policy)

    if (
        SupportedModel(model_type) == SupportedModel.CNN_POLICY
        and not config.use_orig_params
    ):
        from torch.distributed.fsdp.wrap import lambda_auto_wrap_policy

        from rlinf.models.embodiment.modules.resnet_utils import ResNetEncoder

        encoder_policy = functools.partial(
            _module_wrap_policy, module_classes={ResNetEncoder}
        )
        policies.append(encoder_policy)

        def is_state_proj(m):
            return getattr(m, "_fsdp_wrap_name", None) == "state_proj"

        policies.append(
            functools.partial(lambda_auto_wrap_policy, lambda_fn=is_state_proj)
        )

    if hasattr(module, "value_head"):
        from rlinf.models.embodiment.modules.value_head import ValueHead

        value_head_policy = functools.partial(
            _module_wrap_policy, module_classes={ValueHead}
        )
        policies.append(value_head_policy)

    if hasattr(module, "q_head"):
        from rlinf.models.embodiment.modules.q_head import MultiCrossQHead, MultiQHead

        if isinstance(module.q_head, MultiCrossQHead):
            q_head_policy = functools.partial(
                _module_wrap_policy, module_classes={MultiCrossQHead}
            )
        else:
            q_head_policy = functools.partial(
                _module_wrap_policy, module_classes={MultiQHead}
            )
        policies.append(q_head_policy)

    from torch.distributed.fsdp.wrap import lambda_auto_wrap_policy

    policies.append(
        functools.partial(
            lambda_auto_wrap_policy,
            lambda_fn=lambda candidate: (
                getattr(candidate, "_fsdp_wrap_role", None) is not None
            ),
        )
    )

    if module_classes_to_wrap:
        module_classes_to_wrap = _resolve_module_classes_to_wrap(
            module, module_classes_to_wrap
        )
        custom_module_policy = functools.partial(
            _module_wrap_policy, module_classes=module_classes_to_wrap
        )
        policies.append(custom_module_policy)

    # Add transformer layer policies
    if fsdp_transformer_layer_cls_to_wrap is not None:
        transformer_cls_to_wrap = set()
        for layer_class in fsdp_transformer_layer_cls_to_wrap:
            transformer_cls = get_module_class_from_name(module, layer_class)
            if transformer_cls is None:
                raise Exception(
                    "Could not find the transformer layer class to wrap in the model."
                )
            else:
                transformer_cls_to_wrap.add(transformer_cls)

        llm_wrap_policy = functools.partial(
            transformer_auto_wrap_policy,
            # Transformer layer class to wrap
            transformer_layer_cls=transformer_cls_to_wrap,
        )
        policies.append(llm_wrap_policy)

    if no_split_names is not None:
        from torch.distributed.fsdp.wrap import lambda_auto_wrap_policy

        no_split_names = set(_normalize_wrap_targets(no_split_names))

        def lambda_policy_fn(module):
            return (
                hasattr(module, "_fsdp_wrap_name")
                and module._fsdp_wrap_name in no_split_names
            )

        lambda_policy = functools.partial(
            lambda_auto_wrap_policy, lambda_fn=lambda_policy_fn
        )
        policies.append(lambda_policy)

    # Add LoRA lambda policy if enabled
    if is_lora:
        from torch.distributed.fsdp.wrap import lambda_auto_wrap_policy

        def lambda_policy_fn(module):
            return bool(
                len(list(module.named_children())) == 0
                and getattr(module, "weight", None) is not None
                and module.weight.requires_grad
                and getattr(module, "_to_lora", True) is True
            )

        lambda_policy = functools.partial(
            lambda_auto_wrap_policy, lambda_fn=lambda_policy_fn
        )
        policies.append(lambda_policy)

    # Return appropriate policy based on number of policies
    if len(policies) == 0:
        return None
    elif len(policies) == 1:
        return policies[0]
    else:
        # Multiple policies - combine with _or_policy
        from torch.distributed.fsdp.wrap import _or_policy

        return functools.partial(_or_policy, policies=policies)


def _matches_fp32_module(name: str, fp32_modules: tuple[str, ...]) -> bool:
    """Return whether module path ``name`` belongs to any configured fp32 prefix."""
    if not name or not fp32_modules:
        return False
    for target in fp32_modules:
        if (
            name == target
            or name.startswith(f"{target}.")
            or f".{target}" in name
            and (name.endswith(f".{target}") or f".{target}." in name)
        ):
            return True
    return False


def _wrap_fp32_disable_autocast(submodule: torch.nn.Module) -> None:
    """Run ``submodule.forward`` outside AMP autocast so FP32 modules stay FP32."""
    if getattr(submodule, "_rlinf_fp32_autocast_disabled", False):
        return
    orig_forward = submodule.forward

    @functools.wraps(orig_forward)
    def _fp32_forward(*args, **kwargs):
        dev_type = Worker.torch_device_type
        if dev_type is None:
            first_param = next(submodule.parameters(), None)
            dev_type = first_param.device.type if first_param is not None else "cpu"
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            return orig_forward(*args, **kwargs)

    submodule.forward = _fp32_forward
    submodule._rlinf_fp32_autocast_disabled = True


def _cast_output_dtype(output, dtype: torch.dtype):
    if torch.is_tensor(output):
        return output.to(dtype=dtype) if output.is_floating_point() else output
    if isinstance(output, tuple):
        return tuple(_cast_output_dtype(item, dtype) for item in output)
    return output


def install_fp32_residual_stream(
    module: torch.nn.Module,
    compute_dtype: torch.dtype = torch.bfloat16,
) -> None:
    """Keep the residual stream in FP32 while running layer projections in ``compute_dtype``.

    Promotes token embeddings to FP32, casts ``input_layernorm`` and
    ``post_attention_layernorm`` outputs to ``compute_dtype`` so linear
    projections match ``param_dtype`` when FSDP2 sets ``cast_forward_inputs=False``,
    and preserves query/key dtypes across ``apply_rotary_pos_emb``.
    """
    if getattr(module, "_rlinf_fp32_residual_installed", False):
        return

    inner = module
    if not hasattr(inner, "get_input_embeddings") and isinstance(
        getattr(module, "model", None), torch.nn.Module
    ):
        inner = module.model

    get_embed = getattr(inner, "get_input_embeddings", None)
    embed = get_embed() if callable(get_embed) else None
    if embed is None:
        raise ValueError(
            "fp32_residual=True requires the model to expose get_input_embeddings()."
        )
    embed.register_forward_hook(
        lambda _m, _args, out: _cast_output_dtype(out, torch.float32)
    )

    if compute_dtype != torch.float32:
        for submodule in inner.modules():
            for norm_attr in ("input_layernorm", "post_attention_layernorm"):
                norm_mod = getattr(submodule, norm_attr, None)
                if isinstance(norm_mod, torch.nn.Module) and not getattr(
                    norm_mod, "_rlinf_fp32_residual_norm_hooked", False
                ):
                    norm_mod.register_forward_hook(
                        lambda _m, _args, out, dt=compute_dtype: _cast_output_dtype(
                            out, dt
                        )
                    )
                    norm_mod._rlinf_fp32_residual_norm_hooked = True

        # Cast the final language-model norm output back to compute_dtype so
        # lm_head and Fp32HeadLogProbs receive bf16 matching lm_head.weight.
        lm_parents = [inner]
        for attr in ("model", "language_model"):
            child = getattr(inner, attr, None)
            if isinstance(child, torch.nn.Module):
                lm_parents.append(child)
                grandchild = getattr(child, "language_model", None)
                if isinstance(grandchild, torch.nn.Module):
                    lm_parents.append(grandchild)
        for parent in lm_parents:
            final_norm = getattr(parent, "norm", None)
            if isinstance(final_norm, torch.nn.Module) and not getattr(
                final_norm, "_rlinf_fp32_residual_norm_hooked", False
            ):
                final_norm.register_forward_hook(
                    lambda _m, _args, out, dt=compute_dtype: _cast_output_dtype(out, dt)
                )
                final_norm._rlinf_fp32_residual_norm_hooked = True

    candidate_modules = {type(inner).__module__}
    for attr in ("model", "language_model"):
        child = getattr(inner, attr, None)
        if isinstance(child, torch.nn.Module):
            candidate_modules.add(type(child).__module__)
            grandchild = getattr(child, "language_model", None)
            if isinstance(grandchild, torch.nn.Module):
                candidate_modules.add(type(grandchild).__module__)

    for mod_name in candidate_modules:
        modeling = import_module(mod_name)
        rotate = getattr(modeling, "apply_rotary_pos_emb", None)
        if callable(rotate) and not getattr(
            rotate, "_rlinf_fp32_residual_wrapped", False
        ):

            @functools.wraps(rotate)
            def _wrapped_rope(q, k, cos, sin, *args, _orig=rotate, **kwargs):
                q_embed, k_embed = _orig(q, k, cos, sin, *args, **kwargs)
                return q_embed.to(q.dtype), k_embed.to(k.dtype)

            _wrapped_rope._rlinf_fp32_residual_wrapped = True
            modeling.apply_rotary_pos_emb = _wrapped_rope

    module._rlinf_fp32_residual_installed = True


def apply_fsdp2_to_model(
    module,
    config: dict,
    device_mesh: DeviceMesh,
    mp_policy: MixedPrecisionPolicy,
    offload_policy: CPUOffloadPolicy,
    reshard_after_forward: bool,
    fp32_modules: tuple[str, ...] = (),
    fp32_mp_policy: Optional[MixedPrecisionPolicy] = None,
):
    """
    FSDP2 version of module sharding application, corresponding to FSDP1's auto_wrap_policy logic

    Args:
        module: The model to be sharded
        config: Configuration dictionary
        device_mesh: The device mesh to use for sharding
        mp_policy: Mixed precision policy
        offload_policy: CPU offload policy
        reshard_after_forward: Whether to reshard after forward pass

    Returns:
        The sharded model
    """
    if config is None:
        config = {}
    wrap_policy_config = config.get("wrap_policy", {}) or {}
    use_custom_wrap_policy = any(
        key in wrap_policy_config
        for key in (
            "transformer_layer_cls_to_wrap",
            "module_classes_to_wrap",
            "no_split_names",
        )
    )

    if use_custom_wrap_policy:
        fsdp_transformer_layer_cls_to_wrap = _normalize_wrap_targets(
            wrap_policy_config.get("transformer_layer_cls_to_wrap")
        )
        module_classes_to_wrap = wrap_policy_config.get("module_classes_to_wrap")
        no_split_names = _normalize_wrap_targets(
            wrap_policy_config.get("no_split_names")
        )
    else:
        default_transformer_cls_names_to_wrap = _default_no_split_module_names(module)
        fsdp_transformer_layer_cls_to_wrap = _normalize_wrap_targets(
            default_transformer_cls_names_to_wrap
        )
        module_classes_to_wrap = None
        no_split_names = getattr(module, "_no_split_names", None)
        assert (
            len(fsdp_transformer_layer_cls_to_wrap) > 0
            and fsdp_transformer_layer_cls_to_wrap[0] is not None
        )

    transformer_cls_names = set(fsdp_transformer_layer_cls_to_wrap or [])
    custom_module_classes = tuple(
        _resolve_module_classes_to_wrap(module, module_classes_to_wrap)
    )
    no_split_name_set = set(no_split_names or [])
    tie_word_embeddings = getattr(
        getattr(module, "config", None), "tie_word_embeddings", False
    )
    # Models that read embedding weights directly opt out of per-embedding units.
    wrap_embeddings = not tie_word_embeddings and getattr(
        module, "_fsdp_wrap_embeddings", True
    )

    modules_to_shard = []
    fp32_targets = tuple(fp32_modules or ())

    for name, submodule in module.named_modules():
        is_fp32_root = bool(
            fp32_targets
            and any(
                name == target or name.endswith(f".{target}") for target in fp32_targets
            )
        )
        if is_fp32_root and fp32_mp_policy is not None:
            sub_cfg = getattr(submodule, "config", None)
            if sub_cfg is not None:
                sub_cfg._attn_implementation = "sdpa"
            _wrap_fp32_disable_autocast(submodule)
        if (
            submodule.__class__.__name__ in transformer_cls_names
            or (custom_module_classes and isinstance(submodule, custom_module_classes))
            or (
                no_split_name_set
                and getattr(submodule, "_fsdp_wrap_name", None) in no_split_name_set
            )
            or (isinstance(submodule, torch.nn.Embedding) and wrap_embeddings)
            or is_fp32_root
        ):
            use_fp32 = fp32_mp_policy is not None and _matches_fp32_module(
                name, fp32_targets
            )
            modules_to_shard.append(
                (name, submodule, "fp32" if use_fp32 else "transformer_or_embedding")
            )

    # named_modules() returns submodules outermost-first, but fully_shard should
    # be applied inside-out. Reversing ensures child modules are wrapped first,
    # so the parent only shards the remaining (non-wrapped) parameters.
    for name, submodule, module_type in reversed(modules_to_shard):
        sub_mp_policy = (
            fp32_mp_policy
            if module_type == "fp32" and fp32_mp_policy is not None
            else mp_policy
        )
        fully_shard(
            submodule,
            mesh=device_mesh,
            mp_policy=sub_mp_policy,
            offload_policy=offload_policy,
            reshard_after_forward=reshard_after_forward,
        )

    root_kwargs = {
        "mesh": device_mesh,
        "mp_policy": mp_policy,
        "offload_policy": offload_policy,
        "reshard_after_forward": False,
    }

    if _fsdp2_fully_shard_supports_ignored_params():
        ignored_module_classes = config.get(
            "ignored_module_classes"
        ) or wrap_policy_config.get("ignored_module_classes")
        ignored_params = _collect_ignored_params_for_fsdp2(
            module, ignored_module_classes
        )
        root_kwargs["ignored_params"] = ignored_params
    elif (
        "ignored_module_classes" in config
        or "ignored_module_classes" in wrap_policy_config
    ):
        warnings.warn(
            "ignored_module_classes is configured but the current PyTorch version "
            "does not support ignored_params in FSDP2 fully_shard; the setting will "
            "be ignored. Upgrade to PyTorch >= 2.7 for this feature.",
            UserWarning,
            stacklevel=2,
        )

    return fully_shard(module, **root_kwargs)


def get_fsdp2_full_state_dict_all_ranks(
    model: torch.nn.Module, offload_to_cpu: bool = True
):
    """
    Get the full state dict for all ranks
    """
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP2

    with FSDP2.summon_full_params(model, writeback=False):
        state_dict = model.state_dict()
        clean_state_dict = {}
        device = (
            torch.device("cpu") if offload_to_cpu else next(model.parameters()).device
        )

        for key, value in state_dict.items():
            if isinstance(value, torch.Tensor):
                clean_value = (
                    value.to(device, non_blocking=True).full_tensor()
                    if hasattr(value, "full_tensor")
                    else value.to(device, non_blocking=True)
                )
                clean_state_dict[key] = clean_value
            else:
                clean_state_dict[key] = value
        return clean_state_dict


def get_lr_scheduler(
    lr_scheduler: str,
    optimizer: Optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    num_cycles: float = 0.5,
    last_epoch: int = -1,
    min_lr: float = 0.0,
    min_lr_rate: float | None = None,
):
    # only one of min_lr and min_lr_rate should be set. If min_lr_rate is set, min_lr will be ignored.
    if min_lr_rate is not None:
        min_lr = None

    # HF-style (with warmup)
    if lr_scheduler == "constant":
        from torch.optim.lr_scheduler import LambdaLR

        def lr_lambda(current_step):
            if current_step < num_warmup_steps:
                return float(current_step) / float(max(1.0, num_warmup_steps))
            return 1.0

        return LambdaLR(optimizer, lr_lambda, last_epoch=last_epoch)
    elif lr_scheduler == "cosine":
        from transformers.optimization import (
            get_cosine_with_min_lr_schedule_with_warmup,
        )

        return get_cosine_with_min_lr_schedule_with_warmup(
            optimizer=optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps,
            num_cycles=num_cycles,
            last_epoch=last_epoch,
            min_lr_rate=min_lr_rate,
            min_lr=min_lr,
        )
    elif lr_scheduler in ("openpi_cosine", "ref_warmup_cosine"):
        # Warmup starts at peak/(warmup+1) (not 0), ramps linearly to the peak at
        # `num_warmup_steps`, then cosine-decays to `min_lr` over the remaining
        # `num_training_steps - num_warmup_steps` steps. Returned as a multiplier on
        # the optimizer's base lr (the peak).
        from torch.optim.lr_scheduler import LambdaLR

        base_lr = optimizer.param_groups[0]["lr"]
        if min_lr_rate is not None:
            min_mult = min_lr_rate
        elif min_lr and base_lr > 0:
            min_mult = min_lr / base_lr
        else:
            min_mult = 0.0

        def lr_lambda(current_step):
            if current_step < num_warmup_steps:
                init_mult = 1.0 / (num_warmup_steps + 1)
                return init_mult + (1.0 - init_mult) * current_step / max(
                    1, num_warmup_steps
                )
            progress = (current_step - num_warmup_steps) / max(
                1, num_training_steps - num_warmup_steps
            )
            progress = min(1.0, progress)
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_mult + (1.0 - min_mult) * cosine

        return LambdaLR(optimizer, lr_lambda, last_epoch=last_epoch)
    elif lr_scheduler == "fastwam_cosine":
        # FastWAM's official trainer uses a LinearLR warmup followed by a
        # torch CosineAnnealingLR with eta_min=learning_rate*0.01.
        from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

        num_training_steps = max(int(num_training_steps), 1)
        num_warmup_steps = min(max(int(num_warmup_steps), 0), num_training_steps - 1)
        remaining_steps = max(num_training_steps - num_warmup_steps, 1)
        eta_min = optimizer.param_groups[0]["lr"] * 0.01
        main_scheduler = CosineAnnealingLR(
            optimizer,
            T_max=remaining_steps,
            eta_min=eta_min,
            last_epoch=last_epoch,
        )
        if num_warmup_steps <= 0:
            return main_scheduler

        warmup_scheduler = LinearLR(
            optimizer,
            start_factor=1.0 / num_warmup_steps,
            end_factor=1.0,
            total_iters=num_warmup_steps,
            last_epoch=last_epoch,
        )
        return SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, main_scheduler],
            milestones=[num_warmup_steps],
        )
    # PyTorch native
    elif lr_scheduler == "torch_constant":
        from torch.optim.lr_scheduler import ConstantLR

        return ConstantLR(optimizer, factor=1)

    elif lr_scheduler == "torch_cosine":
        from torch.optim.lr_scheduler import CosineAnnealingLR

        return CosineAnnealingLR(
            optimizer,
            T_max=num_training_steps,
            eta_min=1e-6,
        )
    elif lr_scheduler == "lambda_linear":
        # The cosmos-framework LambdaLinearScheduler used by the
        # https://github.com/NVIDIA/cosmos-framework/blob/main/cosmos_framework/utils/functional/lr_scheduler.py
        # Linear warmup from ``f_start`` to the peak ``f_max`` at
        # ``num_warmup_steps``, then linear decay to ``f_min`` over the remaining
        from torch.optim.lr_scheduler import LambdaLR

        f_start, f_max = 1.0e-6, 1.0
        if min_lr_rate is not None:
            f_min = min_lr_rate
        else:
            f_min = 0.0

        def lr_lambda(current_step):
            if current_step < num_warmup_steps:
                return (f_max - f_start) * current_step / max(
                    1, num_warmup_steps
                ) + f_start
            progress = (current_step - num_warmup_steps) / max(
                1, num_training_steps - num_warmup_steps
            )
            progress = min(1.0, progress)
            return f_min + (f_max - f_min) * (1.0 - progress)

        return LambdaLR(optimizer, lr_lambda, last_epoch=last_epoch)
    else:
        raise NotImplementedError(f"Scheduler type {lr_scheduler} is not supported")


def to_local_if_dtensor(tensor: Union[torch.Tensor, DTensor]) -> torch.Tensor:
    """Returns the local shard of the given tensor if it is a DTensor.

    Taken and modified from: https://github.com/NVIDIA/Megatron-LM/blob/605f618f237cda8fa80132bc2ccff933512d5a0d/megatron/core/utils.py#L746
    """
    with torch.no_grad():
        return tensor.to_local() if isinstance(tensor, DTensor) else tensor


@torch.no_grad()
def clip_grad_by_total_norm_(
    parameters: Union[list[Union[torch.Tensor, DTensor]], Union[torch.Tensor, DTensor]],
    max_grad_norm: Union[int, float],
    total_norm: Union[float, torch.Tensor],
):
    """Clips gradient of an iterable of parameters by total norm.

    Taken and modified from: https://github.com/NVIDIA/Megatron-LM/blob/a695b2bd2a0ca9ca63385a48c41a1c5a033cdd1e/megatron/core/optimizer/clip_grads.py#L138

    Note that the gradients are modified in place, in their original dtype.

    Args:
        parameters (Union[list[Union[torch.Tensor, DTensor]], Union[torch.Tensor, DTensor]]):
            An iterable of Tensors or DTensors, or a single Tensor or DTensor
            that will have gradients normalized.
        max_grad_norm (Union[float, int]): Maximum norm of the gradients.
        total_norm (Union[float, torch.Tensor]): The pre-computed total norm of
            the gradients to use for scaling. A tensor norm, as returned by
            ``get_grad_norm(..., as_tensor=True)``, scales on its device
            without reading the norm on the host.
    """
    if isinstance(parameters, (torch.Tensor, DTensor)):
        parameters = [parameters]

    # Grads.
    grads = [
        to_local_if_dtensor(p.grad.detach()) for p in parameters if p.grad is not None
    ]
    if not grads:
        return

    # Scale.
    clip_coeff = max_grad_norm / (total_norm + 1.0e-6)

    from torch.utils._foreach_utils import _has_foreach_support

    if isinstance(clip_coeff, torch.Tensor):
        clip_coeff = clip_coeff.clamp(max=1.0)
        by_key: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = {}
        for g in grads:
            by_key.setdefault((g.device, g.dtype), []).append(g)
        for (dev, dt), group in by_key.items():
            coeff = clip_coeff.to(device=dev, dtype=dt)
            if _has_foreach_support(group, dev):
                torch._foreach_mul_(group, coeff)
            else:
                for g in group:
                    g.mul_(coeff)
    elif clip_coeff < 1.0:
        by_key = {}
        for g in grads:
            by_key.setdefault((g.device, g.dtype), []).append(g)
        for (dev, _), group in by_key.items():
            if _has_foreach_support(group, dev):
                torch._foreach_mul_(group, clip_coeff)
            else:
                for g in group:
                    g.mul_(clip_coeff)


@torch.no_grad()
def get_grad_norm(
    parameters: Union[list[Union[torch.Tensor, DTensor]], Union[torch.Tensor, DTensor]],
    dp_group: torch.distributed.ProcessGroup,
    norm_type: Union[int, float] = 2,
    dtype: torch.dtype = torch.float32,
    as_tensor: bool = False,
) -> Union[float, torch.Tensor]:
    """Calculate the norm of gradients.

    Taken and modified from: https://github.com/NVIDIA/Megatron-LM/blob/a695b2bd2a0ca9ca63385a48c41a1c5a033cdd1e/megatron/core/optimizer/clip_grads.py#L51

    Args:
        parameters (Union[list[Union[torch.Tensor, DTensor]], Union[torch.Tensor, DTensor]]):
            An iterable of Tensors or DTensors, or a single Tensor or DTensor
            that will have gradient norm calculated.
        dp_group (torch.distributed.ProcessGroup): Process group for data parallel communication.
        norm_type (Union[int, float]): Type of the used p-norm. Can be ``'inf'`` for
            infinity norm.
        as_tensor (bool): Return the norm as a 0-d tensor on the gradients'
            device. A p-norm (and colocated foreach infinity norm) then avoids
            synchronizing with the host.

    Returns:
        Union[float, torch.Tensor]: Total norm of the gradients (viewed as a
        single vector), a tensor when ``as_tensor`` is set.
    """
    if isinstance(parameters, (torch.Tensor, DTensor)):
        parameters = [parameters]
    else:
        parameters = list(parameters)

    # Grads.
    grads_for_norm = []
    for p in parameters:
        if p.grad is not None:
            local = to_local_if_dtensor(p.grad.detach())
            grads_for_norm.append(local if local.dtype == dtype else local.to(dtype))

    # Norm parameters.
    norm_type = float(norm_type)

    # If there are no gradients to norm (e.g., no trainable params or all grads are None),
    # directly return 0.0 (on the parameters' device when as_tensor=True).
    if len(grads_for_norm) == 0:
        if as_tensor:
            device = (
                parameters[0].device if len(parameters) > 0 else torch.device("cpu")
            )
            return torch.tensor(0.0, dtype=torch.float, device=device)
        return 0.0

    from torch.utils._foreach_utils import _has_foreach_support

    device = grads_for_norm[0].device
    use_foreach = all(
        grad.device == device for grad in grads_for_norm
    ) and _has_foreach_support(grads_for_norm, device)
    # Calculate norm.
    if norm_type == torch.inf:
        if use_foreach:
            total_norm_cuda = (
                torch.stack(torch._foreach_norm(grads_for_norm, torch.inf))
                .max()
                .reshape(1)
                .to(dtype=torch.float)
            )
        else:
            total_norm = max(grad.abs().max().item() for grad in grads_for_norm)
            total_norm_cuda = torch.tensor(
                [float(total_norm)], dtype=torch.float, device=device
            )
        # Take max across all data-parallel GPUs if using FSDP and then all model-parallel GPUs.
        if dp_group is not None and torch.distributed.get_world_size(dp_group) > 1:
            torch.distributed.all_reduce(
                total_norm_cuda, op=torch.distributed.ReduceOp.MAX, group=dp_group
            )
        if as_tensor:
            return total_norm_cuda[0]
        return float(total_norm_cuda[0].item())

    else:
        # Accumulate p-norm over all gradients with multi-tensor kernel when supported.
        if use_foreach:
            norms = torch._foreach_norm(grads_for_norm, norm_type)
            total_norm = torch.stack(norms).to(dtype=torch.float).pow(norm_type).sum()
        else:
            total_norm = torch.tensor(0.0, dtype=torch.float, device=device)
            for grad in grads_for_norm:
                grad_norm = torch.norm(grad, norm_type).to(device=device)
                total_norm = total_norm + grad_norm**norm_type

        # Sum across all data-parallel GPUs if using FSDP and then all model-parallel GPUs.
        if dp_group is not None and torch.distributed.get_world_size(dp_group) > 1:
            torch.distributed.all_reduce(
                total_norm, op=torch.distributed.ReduceOp.SUM, group=dp_group
            )
        if as_tensor:
            return total_norm ** (1.0 / norm_type)
        total_norm = total_norm.item() ** (1.0 / norm_type)  # type: ignore

    return float(total_norm)


def get_grad_norm_for_mixed_precision(
    params: Iterable[torch.nn.Parameter],
    norm_type: float,
    zero: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """
    Return the gradient norm of parameters ``param`` s, where the gradients are viewed as a single vector.

    The returned norm is in FP32 even if parameters/gradients are in a low precision. This is because the downstream
    use of this return value is a reduction across ranks.
    """
    params_with_grad = [param for param in params if param.grad is not None]
    if len(params_with_grad) == 0:
        # Reuse a tensor for zero to avoid a GPU sync
        return zero
    grads = [param.grad.detach().to(torch.float32) for param in params_with_grad]
    # Compute the gradient norm in FP32, where we treat the gradients as a
    # single vector
    grad_norm = torch.linalg.vector_norm(
        torch.stack(
            [
                torch.linalg.vector_norm(grad, norm_type, dtype=torch.float32)
                for grad in grads
            ],
        ),
        norm_type,
        dtype=torch.float32,
    )
    return grad_norm.to(device=device)


def get_sharding_strategy(strategy_str: str) -> ShardingStrategy:
    """
    Get FSDP sharding strategy from string.

    Args:
        strategy_str (str): The sharding strategy as a string. Can be "full_shard", "shard_grad_op", "hybrid_shard", or "no_shard".

    Returns:
        ShardingStrategy: The corresponding ShardingStrategy enum value.
    """
    SHARDING_STRATEGIES = {
        "full_shard": ShardingStrategy.FULL_SHARD,
        "shard_grad_op": ShardingStrategy.SHARD_GRAD_OP,
        "hybrid_shard": ShardingStrategy.HYBRID_SHARD,
        "no_shard": ShardingStrategy.NO_SHARD,
    }
    assert strategy_str in SHARDING_STRATEGIES, (
        f"Unknown sharding strategy: {strategy_str}"
    )
    return SHARDING_STRATEGIES[strategy_str]


def get_backward_prefetch_strategy(
    prefetch_str: Optional[str],
) -> Optional[BackwardPrefetch]:
    """
    Get the backward prefetch strategy from string.

    Args:
        prefetch_str (Optional[str]): The prefetch strategy as a string. Can be "pre", "post", or None.

    Returns:
        Optional[BackwardPrefetch]: The corresponding BackwardPrefetch enum value or None.
    """
    if prefetch_str is None:
        return None
    BACKWARD_PREFETCH_STRATEGIES = {
        "pre": BackwardPrefetch.BACKWARD_PRE,
        "post": BackwardPrefetch.BACKWARD_POST,
    }
    assert prefetch_str in BACKWARD_PREFETCH_STRATEGIES, (
        f"Unknown backward prefetch strategy: {prefetch_str}"
    )
    return BACKWARD_PREFETCH_STRATEGIES[prefetch_str]


def pack_sequences(
    input_tensor: torch.Tensor,  # [B, seq_len]
    idx_starts: list[int],  # [B]
    idx_ends: list[int],  # [B]
    max_seq_len: int,
    pad_val,
    pad_to_fixed_len: bool = False,
):
    """Concatenate valid segments of multiple sequences into one contiguous sequence (no padding).

    For each sample takes [idx_starts[i]:idx_ends[i]], concatenates in order to length max_seq_len,
    pads at end with pad_val if needed. Used for efficient FSDP forward.

    Args:
        input_tensor: [B, seq_len], may contain padding.
        idx_starts, idx_ends: Valid range per sample (length B); idx_ends is exclusive.
        max_seq_len: Target packed length. pad_val: Fill value for padding.
        pad_to_fixed_len: Whether to pad to fixed max_seq_len.

    Returns:
        1D tensor of shape (max_seq_len). Use unsqueeze(0) for [1, max_seq_len].
    """
    assert len(input_tensor.shape) == 2
    assert input_tensor.shape[0] == len(idx_starts) == len(idx_ends)
    assert sum(idx_ends) - sum(idx_starts) <= max_seq_len

    input_tensors_rm_pad = []
    for idx in range(input_tensor.shape[0]):
        input_tensors_rm_pad.append(input_tensor[idx, idx_starts[idx] : idx_ends[idx]])

    if pad_to_fixed_len:
        pad_len = max_seq_len - (sum(idx_ends) - sum(idx_starts))
        if pad_len > 0:
            pad_tensor = torch.full(
                (pad_len,),
                pad_val,
                dtype=input_tensor.dtype,
                device=input_tensor.device,
            )
            input_tensors_rm_pad.append(pad_tensor)

    output_tensor = torch.cat(input_tensors_rm_pad)
    return output_tensor


def unpack_sequences(
    input_tensor: torch.Tensor,  # [1, max_seq_len]
    idx_starts: list[int],  # [B]
    idx_ends: list[int],  # [B]
    max_seq_len: Optional[int],
    pad_val,
) -> torch.Tensor | TokenRows:
    """Restore packed segments as real-length rows or a dense batch.

    Args:
        input_tensor: Packed sequence [1, packed_len].
        idx_starts, idx_ends: Start/end (exclusive) in packed sequence per sample (length B).
        max_seq_len: Dense output width, or None to return real-length rows.
        pad_val: Fill for non-valid positions.

    Returns:
        Real-length rows when max_seq_len is None; otherwise a tensor with
        valid content in [idx_start, idx_end) and pad_val elsewhere.
    """
    assert len(input_tensor.shape) == 2
    assert input_tensor.shape[0] == 1
    assert len(idx_starts) == len(idx_ends)
    assert sum(idx_ends) - sum(idx_starts) <= input_tensor.shape[1]

    input_tensors_splits = []
    cu_len = 0
    for idx_start, idx_end in zip(idx_starts, idx_ends):
        length = idx_end - idx_start
        input_tensors_splits.append(input_tensor[0, cu_len : cu_len + length])
        cu_len += length

    if max_seq_len is None:
        return input_tensors_splits

    # [B, max_seq_len]
    output_tensor = torch.stack(
        [
            torch.cat(
                [
                    torch.full(
                        (idx_start,),
                        pad_val,
                        dtype=input_tensor.dtype,
                        device=input_tensor.device,
                    ),
                    input_split,
                    torch.full(
                        (max_seq_len - idx_end,),
                        pad_val,
                        dtype=input_tensor.dtype,
                        device=input_tensor.device,
                    ),
                ]
            )
            for idx_start, idx_end, input_split in zip(
                idx_starts, idx_ends, input_tensors_splits
            )
        ]
    )
    return output_tensor


def prepare_pack_fsdp(
    m_batch: dict,
    max_prompt_len,
):
    """Compute segment indices for pack/unpack from batch prompt and response lengths.

    Assumes each sample is left-aligned [prompt | response]. Uses prompt_lengths and
    response_lengths to get [start, end) in the packed sequence per sample.

    Args:
        m_batch: Dict with "prompt_lengths" and "response_lengths", shape (B,) each.
        max_prompt_len: Max prompt length in batch (shared left-padding width).

    Returns:
        idx_starts, idx_ends: Lists of length B; start and end (exclusive) of each sample in packed sequence.
    """
    idx_starts = (max_prompt_len - m_batch["prompt_lengths"]).tolist()
    idx_ends = (max_prompt_len + m_batch["response_lengths"]).tolist()
    return idx_starts, idx_ends


def pack_fsdp_input(
    input_ids: torch.Tensor | TokenRows,
    position_ids: torch.Tensor | TokenRows,
    *,
    idx_starts,
    idx_ends,
    max_seq_len_pack,
    eos_token_id,
    pad_to_fixed_len: bool = False,
):
    """Pack dense inputs or real-length token rows into one FSDP sequence.

    Uses pack_sequences to remove padding; sets attention_mask=None so flash-attn can derive
    cu_seqlens from position_ids.

    Args:
        input_ids, position_ids: Dense [B, seq_len] tensors or real-length rows.
        idx_starts, idx_ends: From prepare_pack_fsdp for dense inputs.
        max_seq_len_pack: Packed length. eos_token_id: Pad value for input_ids end.
        pad_to_fixed_len: Whether to pad to fixed max_seq_len_pack.

    Returns:
        Packed input_ids and position_ids [1, packed_len], and attention_mask=None.
    """
    if isinstance(input_ids, list):
        return (
            torch.cat(input_ids).unsqueeze(0),
            torch.cat(position_ids).unsqueeze(0),
            None,
        )
    input_ids = pack_sequences(
        input_ids,
        idx_starts,
        idx_ends,
        max_seq_len_pack,
        eos_token_id,
        pad_to_fixed_len,
    ).unsqueeze(0)
    position_ids = pack_sequences(
        position_ids, idx_starts, idx_ends, max_seq_len_pack, 0, pad_to_fixed_len
    ).unsqueeze(0)
    # force set attention_mask to None, and transformer will generate cu_seqlens from position_ids
    # only available in fsdp using flash-attn
    attention_mask = None
    return input_ids, position_ids, attention_mask


def unpack_fsdp_logprobs(
    logits,
    input_ids,
    *,
    idx_starts,
    idx_ends,
    max_seq_len_unpack: Optional[int],
    eos_token_id,
    compute_logprobs_fn,
) -> torch.Tensor | TokenRows:
    """Compute packed logprobs and restore their per-sequence token positions.

    Builds response targets from input_ids (shift right + eos), calls compute_logprobs_fn(logits, responses),
    then unpack_sequences with idx_starts/idx_ends. Non-valid positions are 0.

    Args:
        logits: Model logits in packed format. input_ids: Packed [1, packed_len], for building targets.
        idx_starts, idx_ends: From prepare_pack_fsdp.
        max_seq_len_unpack: Dense output width, or None to return real-length rows.
        eos_token_id: Appended when building targets. compute_logprobs_fn: (logits, response_ids) -> logprobs.

    Returns:
        Real-length probability rows, or dense [B, max_seq_len_unpack] logprobs
        with zeros outside the valid segment.
    """
    responses = torch.cat(
        [
            input_ids[:, 1:],
            torch.full(
                (1, 1), eos_token_id, dtype=input_ids.dtype, device=input_ids.device
            ),
        ],
        dim=1,
    )
    logprobs = compute_logprobs_fn(logits, responses)
    logprobs = torch.cat(
        [
            torch.zeros((1, 1), dtype=logits.dtype, device=logits.device),
            logprobs[:, :-1],
        ],
        dim=-1,
    )
    logprobs = unpack_sequences(
        logprobs, idx_starts, idx_ends, max_seq_len_unpack, pad_val=0
    )
    return logprobs


def generate_with_kv_cache(
    model: Union[FSDP, FSDPModule],
    eos_token_id: int,
    pad_token_id: int,
    amp_context: ContextManager,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    multi_modal_inputs: dict[str, torch.Tensor],
    max_new_tokens: int = 128,
) -> torch.Tensor:
    """generate with use_cache/past_key_values, without calling model.generate()."""
    # ------------------------------------------------------------------------------
    # NOTE:
    # This implementation serves as a replacement for `model.generate()`.
    #
    # When FSDP is configured with `full_shard`, the default `generate()` method
    # does not perform the required all-gather operations, which can lead to
    # runtime errors during inference. To avoid this issue, we explicitly perform
    # iterative forward passes and manually compute the next token prediction.
    #
    # The `generate_with_kv_cache` variant further improves generation efficiency
    # by utilizing KV cache to reduce redundant computation across decoding steps.
    # However, this optimization may increase memory consumption and potentially
    # cause out-of-memory (OOM) issues in certain environments.
    #
    # For debugging or in memory-constrained scenarios, it is recommended to fall
    # back to the standard `generate()` implementation.
    # ------------------------------------------------------------------------------

    batch_size = input_ids.size(0)
    generated_ids = input_ids
    generated_attention_mask = attention_mask.to(dtype=torch.long)
    finished = torch.zeros(batch_size, dtype=torch.bool, device=input_ids.device)

    # Qwen-VL models take 3D M-RoPE position ids. Compute them for the prompt
    # here and advance them by one per decoded token: transformers 5 moved this
    # bookkeeping out of prepare_inputs_for_generation and into generate().
    rope_inputs = {
        k: v
        for k, v in multi_modal_inputs.items()
        if k not in ("pixel_values", "pixel_values_videos")
    }
    position_ids, _ = model.model.get_rope_index(
        input_ids, attention_mask=generated_attention_mask, **rope_inputs
    )
    next_position = position_ids.amax(dim=(0, 2)) + 1

    model_inputs = {
        "input_ids": input_ids,
        "position_ids": position_ids,
        **multi_modal_inputs,
    }
    past_key_values = None

    for step in range(max_new_tokens):
        with amp_context:
            outputs = model(
                **model_inputs,
                attention_mask=generated_attention_mask,
                past_key_values=past_key_values,
                use_cache=True,
            )

        logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
        past_key_values = (
            outputs.past_key_values
            if hasattr(outputs, "past_key_values")
            else outputs[1]
        )

        next_token = torch.argmax(logits[:, -1, :], dim=-1)

        # finished sample keeps appending PAD
        next_token = torch.where(
            finished,
            torch.full_like(next_token, pad_token_id),
            next_token,
        )

        generated_ids = torch.cat([generated_ids, next_token.unsqueeze(-1)], dim=-1)

        # unfinished -> 1, finished -> 0
        append_mask = (~finished).to(dtype=generated_attention_mask.dtype).unsqueeze(-1)
        generated_attention_mask = torch.cat(
            [generated_attention_mask, append_mask], dim=-1
        )

        # decode: only the new token; images are already in the KV cache
        model_inputs = {
            "input_ids": next_token.unsqueeze(-1),
            "position_ids": (next_position + step).view(1, -1, 1).expand(3, -1, -1),
        }

        if eos_token_id is not None:
            finished = finished | (next_token == eos_token_id)
            local_all_finished = torch.tensor(
                [int(torch.all(finished))],
                device=generated_ids.device,
                dtype=torch.int32,
            )
            torch.distributed.all_reduce(
                local_all_finished, op=torch.distributed.ReduceOp.MIN
            )

            if local_all_finished.item() == 1:
                break

    return generated_ids


def generate(
    model: Union[FSDP, FSDPModule],
    eos_token_id: int,
    pad_token_id: int,
    amp_context: ContextManager,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    multi_modal_inputs: dict[str, torch.Tensor],
    max_new_tokens: int = 128,
) -> torch.Tensor:
    """Greedy decode without calling HF generate(), compatible with FSDP full_shard."""
    # ------------------------------------------------------------------------------
    # NOTE:
    # This implementation serves as a replacement for `model.generate()`.
    #
    # When FSDP is configured with `full_shard`, the default `generate()` method
    # does not perform the required all-gather operations, which can lead to
    # runtime errors during inference. To avoid this issue, we explicitly perform
    # iterative forward passes and manually compute the next token prediction.
    # ------------------------------------------------------------------------------

    generated_ids = input_ids
    generated_attention_mask = attention_mask.to(dtype=torch.long)
    batch_size = generated_ids.size(0)
    finished = torch.zeros(batch_size, dtype=torch.bool, device=generated_ids.device)

    for _ in range(max_new_tokens):
        with amp_context:
            outputs = model(
                input_ids=generated_ids,
                attention_mask=generated_attention_mask,
                **multi_modal_inputs,
            )

        next_token = torch.argmax(outputs.logits[:, -1, :], dim=-1)

        # Keep finished samples stable.
        if eos_token_id is not None:
            next_token = torch.where(
                finished,
                torch.full_like(next_token, pad_token_id),
                next_token,
            )

        generated_ids = torch.cat([generated_ids, next_token.unsqueeze(-1)], dim=-1)
        append_mask = (~finished).to(dtype=generated_attention_mask.dtype).unsqueeze(-1)
        generated_attention_mask = torch.cat(
            [generated_attention_mask, append_mask], dim=-1
        )

        if eos_token_id is not None:
            finished = finished | (next_token == eos_token_id)
            local_all_finished = torch.tensor(
                [int(torch.all(finished))],
                device=generated_ids.device,
                dtype=torch.int32,
            )
            torch.distributed.all_reduce(
                local_all_finished, op=torch.distributed.ReduceOp.MIN
            )

            if local_all_finished.item() == 1:
                break

    return generated_ids


def _has_accelerator() -> bool:
    """Whether an accelerator platform is attached and available."""
    return Worker.torch_platform is not None and bool(
        Worker.torch_platform.is_available()
    )


def _detect_host_ram_bytes() -> Optional[int]:
    """Return total physical host RAM in bytes, or None if unavailable."""
    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        phys_pages = os.sysconf("SC_PHYS_PAGES")
        if page_size > 0 and phys_pages > 0:
            return int(page_size) * int(phys_pages)
    except (AttributeError, OSError, ValueError):
        pass
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) * 1024
    except OSError:
        pass
    return None


class _PinnedSlab:
    """One fixed-size pinned CPU byte slab sub-allocated via bump pointer."""

    __slots__ = (
        "storage",
        "capacity",
        "offset",
        "active_leases",
        "stream_read_events",
        "pending_events",
    )

    def __init__(self, storage: torch.Tensor):
        self.storage = storage
        self.capacity = int(storage.numel())
        self.offset = 0
        self.active_leases = 0
        self.stream_read_events: dict[Any, Any] = {}
        self.pending_events: list[Any] = []

    def mark_device_read(self, device: torch.device) -> None:
        if device.type == "cpu":
            return
        if not _has_accelerator():
            return
        stream = Worker.torch_platform.current_stream(device)
        event = self.stream_read_events.get(stream)
        if event is None:
            event = Worker.torch_platform.Event()
            self.stream_read_events[stream] = event
        event.record(stream)

    def mark_event(self, event: Optional[Any]) -> None:
        if event is None:
            return
        self.pending_events.append(event)

    def wait_ready(self) -> None:
        if self.stream_read_events:
            for event in self.stream_read_events.values():
                event.synchronize()
            self.stream_read_events.clear()
        if self.pending_events:
            for event in self.pending_events:
                event.synchronize()
            self.pending_events.clear()


class _PinnedActivationHandle:
    """Autograd saved-tensor handle backed by a slice of a reusable pinned slab."""

    __slots__ = (
        "_pool",
        "_slab",
        "cpu_view",
        "device",
        "_pack_stream",
        "_pack_event",
        "_released",
    )

    def __init__(
        self,
        pool: "PinnedActivationPool",
        slab: _PinnedSlab,
        cpu_view: torch.Tensor,
        device: torch.device,
        pack_stream: Optional[Any] = None,
        pack_event: Optional[Any] = None,
    ):
        self._pool: Optional[PinnedActivationPool] = pool
        self._slab: Optional[_PinnedSlab] = slab
        self.cpu_view: Optional[torch.Tensor] = cpu_view
        self.device = device
        self._pack_stream = pack_stream
        self._pack_event = pack_event
        self._released = False

    def unpack(self) -> torch.Tensor:
        assert self.cpu_view is not None and self._slab is not None
        if (
            self._pack_event is not None
            and self.device.type != "cpu"
            and _has_accelerator()
        ):
            cur_stream = Worker.torch_platform.current_stream(self.device)
            if cur_stream != self._pack_stream:
                cur_stream.wait_event(self._pack_event)
        out = self.cpu_view.to(self.device, non_blocking=True)
        self._slab.mark_device_read(self.device)
        return out

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        pool = self._pool
        slab = self._slab
        pack_event = self._pack_event
        self._pool = None
        self._slab = None
        self.cpu_view = None
        self._pack_stream = None
        self._pack_event = None
        if pool is not None and slab is not None:
            # Guard slab reuse if the autograd graph is freed without unpack()
            # while the async D2H copy from _pack() is still in flight.
            pool.release_slab_lease(slab, event=pack_event)
        elif slab is not None and pack_event is not None:
            slab.mark_event(pack_event)

    def __del__(self) -> None:
        try:
            self.release()
        except Exception:
            pass


class PinnedActivationPool:
    """Bounded reusable pinned-memory slab pool for activation CPU offloading.

    PyTorch's built-in ``CachingHostAllocator`` caches pinned blocks by size and
    never returns them to the OS. Under variable-length sequence training, every
    distinct sequence length produces unique tensor byte sizes, causing pinned
    host RSS to grow without bound. This pool allocates a bounded number of
    fixed-size pinned ``uint8`` slabs, sub-allocates aligned views from them,
    and recycles each slab once all autograd handles referencing it are freed.
    Requests that exceed ``slab_bytes`` or ``max_pool_bytes`` return ``None`` so
    callers fall back transparently to pageable CPU memory.

    Long-lived training workers should own a persistent ``PinnedActivationPool``
    instance and pass it to :func:`activation_cpu_offload_context` so slabs are
    reused across micro-batches and freed when the worker is torn down.
    """

    SLAB_ALIGNMENT = 256
    DEFAULT_POOL_CAP_BYTES = 128 * (1024**3)
    DEFAULT_SLAB_MAX_BYTES = 2 * (1024**3)
    DEFAULT_SLAB_MIN_BYTES = 64 * (1024**2)

    @classmethod
    def default_pool_max_bytes(cls) -> int:
        """Compute a safe per-process pinned pool cap from host RAM and local ranks."""
        total_ram = _detect_host_ram_bytes()
        if total_ram is None or total_ram <= 0:
            return 16 * (1024**3)
        local_world_size = 1
        env_local = os.environ.get("NODE_LOCAL_WORLD_SIZE") or os.environ.get(
            "LOCAL_WORLD_SIZE"
        )
        if env_local and env_local.isdigit() and int(env_local) > 0:
            local_world_size = int(env_local)
        per_rank_share = int((total_ram * 0.35) // local_world_size)
        # Keep at least 256 MiB when host has enough RAM, never exceeding 128 GiB/rank.
        return max(
            min(per_rank_share, cls.DEFAULT_POOL_CAP_BYTES),
            min(total_ram // 4, 256 * (1024**2)),
        )

    @classmethod
    def default_slab_bytes(cls, max_pool_bytes: int) -> int:
        """Choose a fixed slab size that packs variable-length layers cleanly."""
        if max_pool_bytes <= 0:
            return 0
        if max_pool_bytes <= cls.DEFAULT_SLAB_MIN_BYTES:
            return max_pool_bytes & ~(cls.SLAB_ALIGNMENT - 1)
        target = min(
            cls.DEFAULT_SLAB_MAX_BYTES,
            max(cls.DEFAULT_SLAB_MIN_BYTES, max_pool_bytes // 16),
        )
        # Round down to 64 MiB multiple so max_pool_bytes divides cleanly into slabs.
        slab = (target // cls.DEFAULT_SLAB_MIN_BYTES) * cls.DEFAULT_SLAB_MIN_BYTES
        return min(slab, max_pool_bytes)

    @classmethod
    def resolve_slab_bytes(
        cls, max_pool_bytes: int, slab_bytes: Optional[int] = None
    ) -> int:
        """Align and clamp ``slab_bytes`` consistently with pool allocation."""
        resolved_max = max(int(max_pool_bytes), 0)
        if slab_bytes is None:
            return cls.default_slab_bytes(resolved_max)
        resolved_slab = max(int(slab_bytes), 0) & ~(cls.SLAB_ALIGNMENT - 1)
        if resolved_max > 0:
            resolved_slab = min(resolved_slab, resolved_max)
        return resolved_slab

    def __init__(
        self,
        max_pool_bytes: Optional[int] = None,
        slab_bytes: Optional[int] = None,
        *,
        slab_allocator: Optional[Callable[[int], torch.Tensor]] = None,
    ):
        self.max_pool_bytes = (
            self.default_pool_max_bytes()
            if max_pool_bytes is None
            else max(int(max_pool_bytes), 0)
        )
        self.slab_bytes = self.resolve_slab_bytes(self.max_pool_bytes, slab_bytes)
        self._slab_allocator = slab_allocator or self._default_slab_allocator
        self._lock = threading.Lock()
        self._free_slabs: deque[_PinnedSlab] = deque()
        self._current_slab: Optional[_PinnedSlab] = None
        self._allocated_slabs = 0
        self.alloc_hits = 0
        self.alloc_fallbacks = 0
        self.slab_reuses = 0

    @staticmethod
    def _default_slab_allocator(num_bytes: int) -> torch.Tensor:
        return torch.empty(
            num_bytes,
            dtype=torch.uint8,
            device="cpu",
            pin_memory=True,
        )

    @property
    def allocated_slabs(self) -> int:
        with self._lock:
            return self._allocated_slabs

    @property
    def allocated_bytes(self) -> int:
        with self._lock:
            return self._allocated_slabs * self.slab_bytes

    @property
    def free_slab_count(self) -> int:
        with self._lock:
            return len(self._free_slabs)

    def try_allocate(
        self, shape: torch.Size, dtype: torch.dtype
    ) -> Optional[tuple[_PinnedSlab, torch.Tensor]]:
        numel = math.prod(shape)
        nbytes = int(numel) * int(torch.empty((), dtype=dtype).element_size())
        aligned = (nbytes + self.SLAB_ALIGNMENT - 1) & ~(self.SLAB_ALIGNMENT - 1)
        if (
            nbytes <= 0
            or self.slab_bytes <= 0
            or aligned > self.slab_bytes
            or self.max_pool_bytes < self.slab_bytes
        ):
            with self._lock:
                self.alloc_fallbacks += 1
            return None

        with self._lock:
            slab = self._current_slab
            if slab is not None and slab.offset + aligned <= slab.capacity:
                if slab.offset == 0:
                    slab.wait_ready()
            else:
                if slab is not None and slab.active_leases == 0:
                    slab.offset = 0
                    self._free_slabs.append(slab)
                self._current_slab = None

                if self._free_slabs:
                    slab = self._free_slabs.popleft()
                    slab.offset = 0
                    slab.wait_ready()
                    self.slab_reuses += 1
                elif (
                    self._allocated_slabs + 1
                ) * self.slab_bytes <= self.max_pool_bytes:
                    try:
                        storage = self._slab_allocator(self.slab_bytes)
                    except RuntimeError:
                        self.alloc_fallbacks += 1
                        return None
                    slab = _PinnedSlab(storage)
                    self._allocated_slabs += 1
                else:
                    self.alloc_fallbacks += 1
                    return None
                self._current_slab = slab

            start = slab.offset
            slab.offset = start + aligned
            slab.active_leases += 1
            self.alloc_hits += 1

        cpu_view = slab.storage[start : start + nbytes].view(dtype).view(shape)
        return slab, cpu_view

    def release_slab_lease(
        self, slab: _PinnedSlab, *, event: Optional[Any] = None
    ) -> None:
        with self._lock:
            if event is not None:
                slab.mark_event(event)
            slab.active_leases -= 1
            if slab.active_leases == 0:
                slab.offset = 0
                if slab is not self._current_slab:
                    self._free_slabs.append(slab)

    def clear(self) -> None:
        """Synchronize and drop all currently idle slabs."""
        with self._lock:
            dropped = len(self._free_slabs)
            for slab in self._free_slabs:
                slab.wait_ready()
            self._free_slabs.clear()
            if self._current_slab is not None and self._current_slab.active_leases == 0:
                self._current_slab.wait_ready()
                self._current_slab = None
                dropped += 1
            self._allocated_slabs = max(self._allocated_slabs - dropped, 0)


def activation_cpu_offload_context(
    enabled: bool = True,
    *,
    pin_memory: bool = True,
    min_bytes: int = 1024 * 1024,
    gpu_memory_threshold_bytes: int = 0,
    pinned_pool_max_bytes: Optional[int] = None,
    pinned_slab_bytes: Optional[int] = None,
    pinned_pool: Optional[PinnedActivationPool] = None,
) -> ContextManager:
    """Offload large autograd saved activations to host memory during forward.

    Parameters, DTensors, parameter views (such as ``nn.Linear`` ``weight.t()``),
    non-accelerator tensors, and tensors smaller than ``min_bytes`` stay on
    device. Under FSDP/FSDP2, wrapping gradient-checkpointed blocks is
    recommended so unsharded parameter tensors outside checkpoints are not
    offloaded.

    When ``gpu_memory_threshold_bytes > 0``, activations remain on the
    accelerator until current device allocation exceeds the threshold,
    splitting long-context checkpointed layers across GPU VRAM and host RAM.

    When ``pin_memory=True``, host buffers are sub-allocated from a bounded
    :class:`PinnedActivationPool`. Long-lived training loops should pass a
    caller-owned persistent ``pinned_pool`` instance for cross-step slab reuse;
    when ``pinned_pool`` is ``None``, a context-scoped pool is created.
    """
    if not enabled:
        return nullcontext()

    pool = (
        pinned_pool
        if pinned_pool is not None
        else (
            PinnedActivationPool(
                max_pool_bytes=pinned_pool_max_bytes,
                slab_bytes=pinned_slab_bytes,
            )
            if pin_memory
            else None
        )
    )

    def _pack(tensor: torch.Tensor):
        if (
            isinstance(tensor, (torch.nn.Parameter, DTensor))
            or isinstance(tensor._base, (torch.nn.Parameter, DTensor))
            or Worker.torch_platform is None
            or Worker.torch_device_type is None
            or tensor.device.type != Worker.torch_device_type
            or tensor.numel() * tensor.element_size() < min_bytes
        ):
            return False, tensor
        if (
            gpu_memory_threshold_bytes > 0
            and Worker.torch_platform.memory_allocated(tensor.device)
            < gpu_memory_threshold_bytes
        ):
            return False, tensor
        if pool is not None:
            allocated = pool.try_allocate(tensor.shape, tensor.dtype)
            if allocated is not None:
                slab, cpu_view = allocated
                pack_stream = None
                pack_event = None
                try:
                    if _has_accelerator():
                        pack_stream = Worker.torch_platform.current_stream(
                            tensor.device
                        )
                        tensor.record_stream(pack_stream)
                        cpu_view.copy_(tensor, non_blocking=True)
                        pack_event = Worker.torch_platform.Event()
                        pack_event.record(pack_stream)
                    else:
                        cpu_view.copy_(tensor, non_blocking=False)
                except BaseException:
                    pool.release_slab_lease(slab, event=pack_event)
                    raise
                return True, _PinnedActivationHandle(
                    pool=pool,
                    slab=slab,
                    cpu_view=cpu_view,
                    device=tensor.device,
                    pack_stream=pack_stream,
                    pack_event=pack_event,
                )
        cpu_buf = torch.empty(
            tensor.shape,
            dtype=tensor.dtype,
            device="cpu",
            pin_memory=False,
        )
        cpu_buf.copy_(tensor, non_blocking=False)
        return True, (tensor.device, cpu_buf)

    def _unpack(packed):
        is_offloaded, payload = packed
        if not is_offloaded:
            return payload
        if isinstance(payload, _PinnedActivationHandle):
            return payload.unpack()
        device, cpu_buf = payload
        return cpu_buf.to(device, non_blocking=True)

    return torch.autograd.graph.saved_tensors_hooks(_pack, _unpack)
