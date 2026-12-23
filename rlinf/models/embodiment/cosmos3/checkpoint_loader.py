# Copyright 2026 The RLinf Authors.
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

"""Load pretrained Cosmos3 weights into the trainable native action model."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp
from torch import nn


def _resolve_local_dcp_dir(model_path: str) -> Path | None:
    checkpoint_path = Path(model_path).expanduser()
    if (checkpoint_path / "model").is_dir():
        checkpoint_path /= "model"
    if not (checkpoint_path / ".metadata").is_file():
        return None
    return checkpoint_path


def _dcp_covers_module(
    model_path: str,
    prefix: str,
    module: nn.Module,
    keys_to_skip_loading: list[str],
) -> bool:
    """Whether a local DCP replaces every persistent tensor under prefix."""
    dcp_dir = _resolve_local_dcp_dir(model_path)
    if dcp_dir is None:
        return False
    metadata = dcp.FileSystemReader(dcp_dir).read_metadata().state_dict_metadata
    from rlinf.models.embodiment.cosmos3.weight_mapping import strip_wrapper_prefixes

    skips = [key for key in keys_to_skip_loading if key]
    state = module.state_dict()
    for param_name, tensor in state.items():
        key = f"{prefix}.{strip_wrapper_prefixes(param_name)}"
        if any(skip in key for skip in skips):
            return False
        entry = metadata.get(key)
        entry_size = getattr(entry, "size", None)
        if entry_size is None or tuple(entry_size) != tuple(tensor.shape):
            return False
    return bool(state)


def native_checkpoint_covers_language_model(
    model: nn.Module, model_path: str, keys_to_skip_loading: list[str]
) -> bool:
    """Whether a local DCP replaces every persistent language-model tensor."""
    return _dcp_covers_module(
        model_path,
        "net.language_model",
        model.net.language_model,
        keys_to_skip_loading,
    )


def load_pretrained_checkpoint(
    model: nn.Module,
    model_path: str,
    checkpoint_format: str,
    keys_to_skip_loading: list[str],
    *,
    native_lora: bool = False,
) -> None:
    """Load a native DCP/VFM checkpoint or a complete Diffusers package.

    ``diffusers`` is a full policy load, including trained action heads. Native
    checkpoints retain the existing warm-start behavior, which skips the keys
    configured for the base model before an RLinf SFT state dict is overlaid.
    """
    checkpoint_format = checkpoint_format.lower()
    if checkpoint_format == "diffusers":
        _load_diffusers_checkpoint(
            model, Path(model_path).expanduser(), native_lora=native_lora
        )
    elif checkpoint_format == "native":
        ema_loaded = _load_native_checkpoint(model, model_path, keys_to_skip_loading)
        if not ema_loaded:
            net_ema = getattr(model, "net_ema", None)
            if net_ema is not None:
                net_ema.load_state_dict(model.net.state_dict())
    else:
        raise ValueError(
            f"Unsupported Cosmos3 checkpoint_format={checkpoint_format!r}; "
            "expected 'native' or 'diffusers'."
        )


def _load_diffusers_checkpoint(
    model: nn.Module, checkpoint_path: Path, *, native_lora: bool = False
) -> None:
    """Use cosmos-framework's checked Diffusers → native tensor mapping."""
    from cosmos_framework.inference.model import (
        _diffusers_weight_map,
        _DiffusersHuggingFaceStorageReader,
        _DiffusersLoadPlanner,
        _is_diffusers_checkpoint,
    )

    if not _is_diffusers_checkpoint(checkpoint_path):
        raise ValueError(
            f"Cosmos3 Diffusers checkpoint is missing model_index.json and "
            f"indexed transformer shards: {checkpoint_path}"
        )
    net = getattr(model, "net", None)
    if net is None:
        raise TypeError("Cosmos3 Diffusers loading requires a model.net network")

    mapped_keys = {
        key.removeprefix("transformer.")
        for key in _diffusers_weight_map(checkpoint_path)
    }
    required_action_keys = {
        "action_modality_embed",
        "action_proj_in.fc.weight",
        "action_proj_out.fc.weight",
    }
    missing_action_keys = required_action_keys - mapped_keys
    if missing_action_keys:
        raise ValueError(
            "Cosmos3 actor checkpoint is missing trained action weights: "
            + ", ".join(sorted(missing_action_keys))
        )

    state_dict = net.state_dict()
    planner = _DiffusersLoadPlanner(checkpoint_path)
    target_state = planner._normalize_target_state_dict(state_dict)
    remapped, loaded_keys = planner._build_remapped_state_dict(target_state)
    fresh_adapter_keys = set()
    if native_lora:
        from cosmos_framework.utils.generator.lora import LoraInjectedLinear

        from rlinf.models.embodiment.cosmos3.weight_mapping import (
            strip_wrapper_prefixes,
        )

        adapter_keys = {
            f"{strip_wrapper_prefixes(name)}.{adapter}.weight"
            for name, module in net.named_modules()
            if isinstance(module, LoraInjectedLinear)
            for adapter in ("lora_A", "lora_B")
        }
        if not adapter_keys:
            raise ValueError("Native LoRA was requested but no Cosmos adapters exist")
        if loaded_keys & adapter_keys and not adapter_keys <= loaded_keys:
            raise ValueError(
                "Cosmos checkpoint contains only part of the native LoRA adapters"
            )
        fresh_adapter_keys = adapter_keys - loaded_keys
        # Fresh adapter tensors are initialized by the builder; base coverage stays strict.
        state_dict = {
            name: tensor
            for name, tensor in state_dict.items()
            if strip_wrapper_prefixes(name) not in fresh_adapter_keys
        }
    missing_keys = set(target_state) - loaded_keys - fresh_adapter_keys
    if missing_keys:
        raise ValueError(
            "Cosmos3 full checkpoint must cover every model tensor because random "
            f"initialization is skipped; missing: {sorted(missing_keys)[:10]}"
        )

    # The framework's public from_pretrained_dcp builds a second, full model.
    # Load directly into the native model already constructed for RLinf FSDP.
    # Each rank loads its local CPU replica before FSDP sharding, so no_dist
    # also avoids pickling the framework's regex-based custom load planner.
    if native_lora and all(
        tensor.device.type == "cpu" for tensor in state_dict.values()
    ):
        _load_mapped_cpu_weights(
            net, state_dict, remapped, planner.weight_map, checkpoint_path
        )
    else:
        dcp.load(
            state_dict=state_dict,
            storage_reader=_DiffusersHuggingFaceStorageReader(checkpoint_path),
            planner=planner,
            no_dist=True,
        )
    net_ema = getattr(model, "net_ema", None)
    if net_ema is not None:
        net_ema.load_state_dict(net.state_dict())


def _load_mapped_cpu_weights(
    net: nn.Module,
    state: dict,
    remapped: dict,
    weight_map: dict[str, str],
    checkpoint_path: Path,
) -> None:
    """Assign CPU file views so frozen replicas share checkpoint pages."""
    from safetensors import safe_open

    target_names = {id(tensor): name for name, tensor in state.items()}
    files: dict[str, list[str]] = {}
    for source_name in remapped:
        files.setdefault(weight_map[source_name], []).append(source_name)
    aliases: dict[int, list[str]] = {}
    for name, parameter in net.named_parameters(remove_duplicate=False):
        aliases.setdefault(id(parameter), []).append(name)
    mapped = {}
    for filename, names in files.items():
        with safe_open(
            checkpoint_path / filename, framework="pt", device="cpu"
        ) as reader:
            for source_name in names:
                target = remapped[source_name]
                value = reader.get_tensor(source_name)
                if value.shape != target.shape:
                    raise ValueError(
                        f"Cosmos tensor {source_name} has shape {tuple(value.shape)}, "
                        f"expected {tuple(target.shape)}"
                    )
                mapped[target_names[id(target)]] = value.to(dtype=target.dtype)
    net.load_state_dict(mapped, strict=False, assign=True)
    # Assigning tensors must retain any weight ties in the native network.
    for names in aliases.values():
        if len(names) > 1:
            parameter = net.get_parameter(names[-1])
            for name in names[:-1]:
                parent, _, child = name.rpartition(".")
                setattr(net.get_submodule(parent), child, parameter)


def load_native_lora_weights(
    net: nn.Module, path: str, *, rank: int, alpha: int
) -> None:
    """Restore a complete native adapter state without replacing base weights."""
    from rlinf.models.embodiment.cosmos3.weight_mapping import strip_wrapper_prefixes

    checkpoint = Path(path).expanduser()
    if checkpoint.is_dir():
        config = json.loads((checkpoint / "adapter_config.json").read_text())
        if config["lora_rank"] != rank or config["lora_alpha"] != alpha:
            raise ValueError("Native LoRA checkpoint rank/alpha differs from the model")
        checkpoint /= "adapter_weights.pt"
    state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    expected = {
        strip_wrapper_prefixes(name): name
        for name, _ in net.named_parameters()
        if name.endswith(("lora_A.weight", "lora_B.weight"))
    }
    adapters = {}
    for raw_name, tensor in state.items():
        name = (
            strip_wrapper_prefixes(raw_name).removeprefix("omni.").removeprefix("net.")
        )
        if not name.endswith(("lora_A.weight", "lora_B.weight")):
            continue
        if name in adapters:
            raise ValueError(f"Multiple native LoRA tensors normalize to {name}")
        adapters[name] = tensor
    if adapters.keys() != expected.keys():
        raise ValueError("Native LoRA checkpoint must contain every adapter tensor")
    target = dict(net.named_parameters())
    for name, tensor in adapters.items():
        if tensor.shape != target[expected[name]].shape:
            raise ValueError(f"Native LoRA tensor {name} has an incompatible shape")
    # load_state_dict hooks consume state-dict names rather than module-wrapper names.
    state_names = {strip_wrapper_prefixes(name): name for name in net.state_dict()}
    net.load_state_dict(
        {state_names[name]: tensor for name, tensor in adapters.items()}, strict=False
    )


def _load_native_checkpoint(
    model: nn.Module, model_path: str, keys_to_skip_loading: list[str]
) -> bool:
    """Warm-start the native model from Cosmos VFM safetensors or DCP.

    Returns whether ``model.net_ema`` was populated from the checkpoint.
    """
    from cosmos_framework.utils.generator.model_loader import (
        _is_safetensors_checkpoint,
        _load_model,
    )

    if _is_safetensors_checkpoint(model_path, None):
        from cosmos_framework.model.generator.utils.safetensors_loader import (
            load_vfm_model,
        )

        skip_patterns = [f".*{re.escape(key)}.*" for key in keys_to_skip_loading]
        net = getattr(model, "net", model)
        load_vfm_model(
            net,
            model_path,
            credential_path=None,
            parallel_dims=getattr(model, "parallel_dims", None),
            skip_patterns=skip_patterns or None,
        )
        return False

    expanded_path = os.path.expanduser(model_path)
    dcp_dir = (
        os.path.join(expanded_path, "model")
        if os.path.isdir(os.path.join(expanded_path, "model"))
        else expanded_path
    )
    _load_model(
        model,
        dcp_dir,
        credential_path=None,
        keys_to_skip_loading=keys_to_skip_loading or None,
    )
    net_ema = getattr(model, "net_ema", None)
    if net_ema is None:
        return True
    return _dcp_covers_module(dcp_dir, "net_ema", net_ema, keys_to_skip_loading)
