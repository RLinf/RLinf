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

"""Helpers for SGLang ``ServerArgs`` passthrough, env resolution, and RL MTP guards."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping
from typing import Any, Optional

from omegaconf import DictConfig, OmegaConf


def _to_plain_mapping(raw_value: Any, *, config_path: str) -> dict[str, Any]:
    """Convert an optional mapping or DictConfig to a plain ``dict``."""
    if raw_value is None:
        return {}
    if isinstance(raw_value, DictConfig):
        resolved = OmegaConf.to_container(raw_value, resolve=True)
    elif isinstance(raw_value, Mapping):
        resolved = dict(raw_value)
    else:
        raise ValueError(
            f"{config_path} must be a mapping, got {type(raw_value).__name__} ({raw_value!r})."
        )
    if not isinstance(resolved, dict):
        raise ValueError(
            f"{config_path} must resolve to a mapping, got {type(resolved).__name__}."
        )
    return resolved


def _format_dtype(dtype: Any) -> Optional[str]:
    """Normalize a ``torch.dtype`` or string to SGLang's string dtype choice."""
    if dtype is None:
        return None
    return str(dtype).removeprefix("torch.")


def _check_reserved_keys(plain_cfg: Mapping[str, Any]) -> None:
    """Reject non-string, managed, or first-class-owned keys in ``rollout.sglang``."""
    managed_keys = frozenset(
        {
            "host",
            "port",
            "nccl_port",
            "dist_init_addr",
            "nnodes",
            "node_rank",
            "base_gpu_id",
            "gpu_id_step",
            "pp_size",
            "load_format",
            "skip_server_warmup",
            "api_key",
        }
    )
    first_class_owners = {
        "model_path": "rollout.model.model_path",
        "trust_remote_code": "rollout.model.trust_remote_code",
        "dtype": "rollout.model.precision",
        "tp_size": "rollout.tensor_parallel_size",
        "mem_fraction_static": "rollout.gpu_memory_utilization",
        "max_running_requests": "rollout.max_running_requests",
        "disable_cuda_graph": "rollout.enforce_eager",
        "enable_memory_saver": "rollout.enforce_eager",
        "cuda_graph_max_bs": "rollout.cuda_graph_max_bs",
        "cuda_graph_max_bs_decode": "rollout.cuda_graph_max_bs",
        "enable_torch_compile": "rollout.sglang.use_torch_compile",
        "skip_tokenizer_init": "rollout.detokenize",
    }
    for key in plain_cfg:
        if not isinstance(key, str):
            raise ValueError(
                f"rollout.sglang keys must be strings, got {type(key).__name__} ({key!r})."
            )
        if key in managed_keys:
            raise ValueError(
                f"rollout.sglang must not set RLinf-managed field {key!r}."
            )
        owner = first_class_owners.get(key)
        if owner is not None:
            raise ValueError(
                f"rollout.sglang must not set {key!r}; configure {owner!r} instead."
            )


def _normalize_speculative_algorithm(algorithm: Any) -> Optional[str]:
    """Return the normalized algorithm name, or ``None`` when disabled."""
    if algorithm is None:
        return None
    normalized = str(algorithm).strip().upper()
    if not normalized or normalized == "NONE":
        return None
    return normalized


def _has_draft_weights(algorithm: str) -> bool:
    """Return whether the speculative algorithm owns separate draft model weights."""
    return algorithm != "NGRAM"


def _is_dummy_load_format(load_format: Any) -> bool:
    """Return whether ``load_format`` selects SGLang's dummy weight loader."""
    return isinstance(load_format, str) and load_format.strip().lower() == "dummy"


def _validate_attn_cp_size(args: Mapping[str, Any]) -> None:
    """Reject SGLang attention context parallelism under RL weight sync."""
    attn_cp_size = args.get("attn_cp_size")
    if (
        isinstance(attn_cp_size, int)
        and not isinstance(attn_cp_size, bool)
        and attn_cp_size > 1
    ):
        raise ValueError(
            "rollout.sglang.attn_cp_size > 1 is not supported with RL weight "
            "synchronization because placement and resharding do not account "
            f"for attention context parallelism, got attn_cp_size={attn_cp_size!r}."
        )


def _validate_unbiased_thresholds(args: Mapping[str, Any]) -> None:
    """Require configured speculative acceptance thresholds to equal 1.0."""
    for threshold_key in (
        "speculative_accept_threshold_single",
        "speculative_accept_threshold_acc",
    ):
        threshold_value = args.get(threshold_key)
        if threshold_value is None:
            continue
        if (
            isinstance(threshold_value, bool)
            or not isinstance(threshold_value, (int, float))
            or float(threshold_value) != 1.0
        ):
            raise ValueError(
                f"Unbiased RL speculative decoding requires {threshold_key} == 1.0, "
                f"got {threshold_value!r}."
            )


def _validate_speculative_config(
    plain_cfg: Mapping[str, Any],
    *,
    sync_mtp: bool,
) -> None:
    """Run placement- and SGLang-independent speculative checks at config load."""
    algorithm = _normalize_speculative_algorithm(plain_cfg.get("speculative_algorithm"))
    if algorithm is None:
        return

    _validate_unbiased_thresholds(plain_cfg)

    if sync_mtp or not _has_draft_weights(algorithm):
        return

    if _is_dummy_load_format(plain_cfg.get("speculative_draft_load_format")):
        raise ValueError(
            "Speculative decoding with unsynced draft weights cannot use "
            "speculative_draft_load_format='dummy' because draft weights would "
            "stay randomly initialized."
        )


def needs_offload_draft_backup_check(
    sglang_cfg: Any,
    *,
    enforce_eager: bool,
    sync_mtp: bool,
) -> bool:
    """Return whether ``sglang_cfg`` disables draft CPU backup under offload.

    Allows callers such as ``validate_cfg`` to resolve ``ComponentPlacement``
    only when an offload check can actually reject the configuration.
    """
    if enforce_eager or sync_mtp:
        return False
    plain_cfg = _to_plain_mapping(sglang_cfg, config_path="rollout.sglang")
    algorithm = _normalize_speculative_algorithm(plain_cfg.get("speculative_algorithm"))
    if algorithm is None or not _has_draft_weights(algorithm):
        return False
    return (
        not plain_cfg.get("enable_weights_cpu_backup", False)
        and plain_cfg.get("enable_draft_weights_cpu_backup") is False
    )


def validate_sglang_offload_speculative_config(
    sglang_cfg: Any,
    *,
    enforce_eager: bool,
    sync_mtp: bool,
    will_offload: bool,
) -> None:
    """Reject disabling draft CPU backup when placement offloads SGLang rollout."""
    if will_offload and needs_offload_draft_backup_check(
        sglang_cfg,
        enforce_eager=enforce_eager,
        sync_mtp=sync_mtp,
    ):
        raise ValueError(
            "Speculative decoding with enable_memory_saver=True and unsynced "
            "draft weights cannot disable enable_draft_weights_cpu_backup "
            "unless enable_weights_cpu_backup=True; release/resume would lose "
            "draft weights."
        )


def _apply_rl_speculative_guards(
    merged_args: dict[str, Any],
    *,
    valid_fields: set[str],
    sync_mtp: bool,
    is_rl_weight_sync: bool,
    will_offload: bool,
    log_info: Callable[[str], None],
) -> None:
    """Enforce RL speculative-decoding invariants on ``merged_args`` in place."""
    algorithm = _normalize_speculative_algorithm(
        merged_args.get("speculative_algorithm")
    )
    if algorithm is None:
        merged_args.pop("speculative_algorithm", None)
        return

    if is_rl_weight_sync:
        _validate_unbiased_thresholds(merged_args)

    if sync_mtp or not _has_draft_weights(algorithm):
        return

    if is_rl_weight_sync:
        draft_load_format = merged_args.get("speculative_draft_load_format")
        if _is_dummy_load_format(draft_load_format):
            raise ValueError(
                "Speculative decoding with weight_reload='sync' and unsynced "
                "draft weights cannot use speculative_draft_load_format='dummy' "
                "because draft weights would stay randomly initialized."
            )
        if merged_args.get("load_format") == "dummy":
            if merged_args.get("speculative_token_map"):
                # EAGLEWorker clones target lm_head[hot_token_id] at init, so
                # dummy target weights would corrupt the draft head even when
                # speculative_draft_load_format is explicitly configured.
                merged_args["load_format"] = "auto"
                log_info(
                    "Speculative decoding with speculative_token_map and unsynced "
                    "draft weights: using load_format='auto' so target lm_head "
                    "cloning receives checkpoint weights."
                )
            elif draft_load_format is None:
                if "speculative_draft_load_format" in valid_fields:
                    merged_args["speculative_draft_load_format"] = "auto"
                    log_info(
                        "Speculative decoding with load_format='dummy' and unsynced "
                        "draft weights: setting speculative_draft_load_format='auto' "
                        "to load draft weights from checkpoint while keeping dummy "
                        "target init."
                    )
                else:
                    merged_args["load_format"] = "auto"
                    log_info(
                        "Speculative decoding with load_format='dummy' and unsynced "
                        "draft weights: installed SGLang lacks "
                        "speculative_draft_load_format; falling back to "
                        "load_format='auto' so draft weights load from checkpoint."
                    )

    if (
        will_offload
        and merged_args.get("enable_memory_saver", False)
        and not merged_args.get("enable_weights_cpu_backup", False)
    ):
        draft_cpu_backup = merged_args.get("enable_draft_weights_cpu_backup")
        if draft_cpu_backup is False:
            raise ValueError(
                "Speculative decoding with enable_memory_saver=True and unsynced "
                "draft weights cannot disable enable_draft_weights_cpu_backup "
                "unless enable_weights_cpu_backup=True; release/resume would "
                "lose draft weights."
            )
        if not draft_cpu_backup:
            if "enable_draft_weights_cpu_backup" in valid_fields:
                merged_args["enable_draft_weights_cpu_backup"] = True
                log_info(
                    "Speculative decoding with enable_memory_saver=True and "
                    "unsynced draft weights: enabling "
                    "enable_draft_weights_cpu_backup=True to preserve draft "
                    "weights across release/resume."
                )
            else:
                raise ValueError(
                    "Speculative decoding with enable_memory_saver=True and "
                    "unsynced draft weights requires "
                    "enable_draft_weights_cpu_backup support in SGLang so draft "
                    "weights survive release/resume."
                )


def get_server_args_fields(server_args_cls: Any) -> set[str]:
    """Return valid ``ServerArgs`` field names across SGLang versions.

    Supports both ``dataclass`` (SGLang <=0.5.19) and ``msgspec.Struct``
    (SGLang 0.5.22+).

    Args:
        server_args_cls: Imported SGLang ``ServerArgs`` type.

    Returns:
        Set of field names accepted by ``server_args_cls``.

    Raises:
        TypeError: If ``server_args_cls`` is neither a dataclass nor a
            ``msgspec.Struct``.
    """
    if dataclasses.is_dataclass(server_args_cls):
        return {field.name for field in dataclasses.fields(server_args_cls)}
    struct_fields = getattr(server_args_cls, "__struct_fields__", None)
    if struct_fields is not None:
        return set(struct_fields)
    raise TypeError(
        f"Unsupported ServerArgs type {server_args_cls!r}: "
        "expected dataclass or msgspec.Struct."
    )


def validate_env(
    env_cfg: Any,
    *,
    backend_type: str,
    session_server_enabled: bool = False,
) -> dict[str, str]:
    """Validate ``rollout.sglang.env`` for spawned SGLang server subprocesses.

    Args:
        env_cfg: Configured ``rollout.sglang.env`` mapping or ``None``.
        backend_type: Configured ``rollout.sglang.backend_type``.
        session_server_enabled: Whether ``session_server.enable`` is active.

    Returns:
        Validated ``dict[str, str]`` mapping.

    Raises:
        ValueError: If keys or values are not strings, scheduler-managed device
            visibility variables are overridden, ``env_cfg`` is non-empty under
            ``backend_type='engine'``, or ``SGLANG_TIMEOUT_KEEP_ALIVE`` is set
            while ``session_server.enable`` owns it.
    """
    reserved_env_keys = frozenset(
        {
            "CUDA_VISIBLE_DEVICES",
            "HIP_VISIBLE_DEVICES",
            "ROCR_VISIBLE_DEVICES",
            "ASCEND_RT_VISIBLE_DEVICES",
            "MACA_VISIBLE_DEVICES",
            "MUSA_VISIBLE_DEVICES",
            "SUPA_VISIBLE_DEVICES",
        }
    )
    plain_env = _to_plain_mapping(env_cfg, config_path="rollout.sglang.env")
    for key, value in plain_env.items():
        if not isinstance(key, str) or not key:
            raise ValueError(
                f"rollout.sglang.env keys must be non-empty strings, "
                f"got {type(key).__name__} ({key!r})."
            )
        if not isinstance(value, str):
            raise ValueError(
                f"rollout.sglang.env[{key!r}] must be a string "
                f"(quote values such as '1' in YAML), got {type(value).__name__} ({value!r})."
            )
        if key in reserved_env_keys:
            raise ValueError(
                f"rollout.sglang.env must not override scheduler-managed device "
                f"visibility variable {key!r}."
            )
    if plain_env and backend_type != "server":
        raise ValueError(
            "rollout.sglang.env is only supported with rollout.sglang.backend_type='server', "
            f"got backend_type={backend_type!r} with keys {sorted(plain_env)}."
        )
    if session_server_enabled and "SGLANG_TIMEOUT_KEEP_ALIVE" in plain_env:
        raise ValueError(
            "rollout.sglang.env must not set 'SGLANG_TIMEOUT_KEEP_ALIVE' when "
            "session_server.enable is true; configure "
            "session_server.engine_keep_alive_s instead."
        )
    return plain_env


def validate_sglang_config(
    sglang_cfg: Any,
    *,
    sync_mtp: bool = False,
    is_rl_training: bool = False,
) -> None:
    """Validate LLM ``rollout.sglang`` keys, ``env``, and placement-independent guards.

    Unknown ``ServerArgs`` field checks run later in ``build_server_args`` once
    the worker imports SGLang. Placement-dependent offload guards run in
    ``validate_sglang_offload_speculative_config`` once cluster placement is
    available.

    Args:
        sglang_cfg: Configured ``rollout.sglang`` mapping.
        sync_mtp: Whether actor weight sync updates MTP draft weights.
        is_rl_training: Whether this rollout config belongs to an RL training run.
    """
    plain_cfg = _to_plain_mapping(sglang_cfg, config_path="rollout.sglang")
    validate_env(
        plain_cfg.get("env"),
        backend_type=plain_cfg.get("backend_type", "engine"),
    )
    _check_reserved_keys(plain_cfg)
    memory_backend = plain_cfg.get("memory_backend", "torch_memory_saver")
    if memory_backend not in ("torch_memory_saver", "gms", "gms_shadow"):
        raise ValueError(
            f"Unsupported rollout.sglang.memory_backend: {memory_backend!r}"
        )
    if not isinstance(plain_cfg.get("standby", False), bool):
        raise ValueError("rollout.sglang.standby must be a boolean")
    if plain_cfg.get("standby") and memory_backend == "torch_memory_saver":
        raise ValueError("SGLang standby requires memory_backend=gms")
    if memory_backend != "torch_memory_saver":
        if plain_cfg.get("backend_type", "engine") != "server":
            raise ValueError("GMS requires rollout.sglang.backend_type=server")
        if plain_cfg.get("enable_weights_cpu_backup") or plain_cfg.get(
            "speculative_algorithm"
        ):
            raise ValueError(
                "GMS requires actor sync without CPU backup or speculative decoding"
            )
    if is_rl_training:
        _validate_attn_cp_size(plain_cfg)
        _validate_speculative_config(plain_cfg, sync_mtp=sync_mtp)


def resolve_extra_env(
    sglang_cfg: Optional[Mapping[str, Any] | DictConfig],
    *,
    backend_type: str = "server",
    server_type: str = "srt",
    session_server_enabled: bool = False,
    engine_keep_alive_s: Optional[int] = None,
    use_media_urls: bool = True,
) -> Optional[dict[str, str]]:
    """Build subprocess environment overrides for ``SGLangServerProcess``.

    Validates ``env`` for all backends so secondary rollout groups on
    ``backend_type='engine'`` fail fast rather than silently ignoring ``env``.

    Args:
        sglang_cfg: Configured ``rollout.sglang`` mapping or ``None``.
        backend_type: Configured ``rollout.sglang.backend_type``.
        server_type: Native server runtime, ``srt`` or ``embodied``.
        session_server_enabled: Whether ``session_server.enable`` is active.
        engine_keep_alive_s: Keep-alive seconds when ``session_server_enabled``
            is true.
        use_media_urls: Whether ``session_server.use_media_urls`` is active.

    Returns:
        Environment overrides to apply inside the spawned server child, or
        ``None`` when empty or not running in ``server`` mode.
    """
    raw_env = None if sglang_cfg is None else sglang_cfg.get("env", None)
    resolved_env = validate_env(
        raw_env,
        backend_type=backend_type,
        session_server_enabled=session_server_enabled,
    )
    if backend_type != "server":
        return None
    if session_server_enabled:
        if engine_keep_alive_s is None:
            raise ValueError(
                "engine_keep_alive_s is required when session_server_enabled is true."
            )
        resolved_env["SGLANG_TIMEOUT_KEEP_ALIVE"] = str(engine_keep_alive_s)
        if server_type == "srt":
            # Preserve caller-supplied token IDs (TITO multimodal mode)
            # even when SGLang's uncached multimodal preprocessing fallback
            # executes instead of the cached compose_image_artifacts path.
            resolved_env.setdefault("SGLANG_MM_AVOID_RETOKENIZE", "1")
            if use_media_urls:
                # SGLang's get_image_bytes() defaults REQUEST_TIMEOUT to 3 s,
                # which can time out on a rare /media/<sha256> fallback fetch.
                resolved_env.setdefault("REQUEST_TIMEOUT", "30")
    return resolved_env or None


def build_server_args(
    *,
    derived_args: Mapping[str, Any],
    sglang_cfg: Mapping[str, Any] | DictConfig,
    valid_fields: set[str],
    sync_mtp: bool,
    is_rl_weight_sync: bool,
    will_offload: bool,
    auto_trust_mm_hashes: bool = False,
    log_info: Callable[[str], None],
) -> dict[str, Any]:
    """Assemble and validate pure-dict ``ServerArgs`` kwargs for ``SGLangWorker``.

    Forwards all non-control keys under ``rollout.sglang`` directly to SGLang
    ``ServerArgs`` and returns a plain dictionary so the backend instantiates
    ``ServerArgs`` only once at startup.

    Args:
        derived_args: RLinf-derived and runtime-managed ``ServerArgs`` fields.
        sglang_cfg: Configured ``rollout.sglang`` mapping.
        valid_fields: Non-empty set of valid field names of the installed
            ``ServerArgs`` class.
        sync_mtp: Whether actor weight sync updates MTP draft weights.
        is_rl_weight_sync: Whether ``weight_reload == 'sync'``.
        will_offload: Whether this worker will offload/onload GPU memory
            (collocated or auto ``weight_reload`` in ``('sync', 'cpu')``).
        auto_trust_mm_hashes: Whether SessionServer serves content-addressed
            ``/media/<sha256>`` URLs so positive ``mm_preprocess_cache_size_mb``
            can auto-enable ``trust_mm_content_hashes``.
        log_info: Info logger callback.

    Returns:
        Validated ``ServerArgs`` kwargs dictionary.

    Raises:
        ValueError: On empty ``valid_fields``, reserved/first-class conflicts,
            unknown ``ServerArgs`` fields under ``rollout.sglang``, or RL
            speculative safety-guard violations.
    """
    if not valid_fields:
        raise ValueError(
            "valid_fields must be non-empty when building SGLang ServerArgs."
        )

    plain_cfg = _to_plain_mapping(sglang_cfg, config_path="rollout.sglang")
    _check_reserved_keys(plain_cfg)

    control_keys = frozenset(
        {
            "backend_type",
            "memory_backend",
            "standby",
            "serving_mode",
            "server",
            "enable_ep_moe",
            "use_torch_compile",
            "env",
        }
    )
    passthrough_items = {
        key: value for key, value in plain_cfg.items() if key not in control_keys
    }
    unknown_keys = sorted(key for key in passthrough_items if key not in valid_fields)
    if unknown_keys:
        raise ValueError(
            f"Unknown SGLang ServerArgs field(s) in rollout.sglang: {unknown_keys}."
        )

    merged_args: dict[str, Any] = dict(derived_args)
    for field_name, field_value in passthrough_items.items():
        if field_value is None or field_name in derived_args:
            continue
        merged_args[field_name] = field_value

    if (
        auto_trust_mm_hashes
        and "trust_mm_content_hashes" in valid_fields
        and "trust_mm_content_hashes" not in merged_args
    ):
        cache_mb = merged_args.get("mm_preprocess_cache_size_mb")
        if (
            isinstance(cache_mb, (int, float))
            and not isinstance(cache_mb, bool)
            and cache_mb > 0
        ):
            # SessionServer serves content-addressed /media/<sha256> URLs and
            # TokenizerManager infers mm_content_hashes from the URL path, so
            # trusting those digests unlocks zero-I/O preprocess cache hits.
            merged_args["trust_mm_content_hashes"] = True

    if plain_cfg.get("memory_backend") in ("gms", "gms_shadow"):
        # SGLang 0.5.22's default breakable prefill graph rejects a pauseable
        # memory saver. Leave decode graphs on and honor explicit backends.
        merged_args.setdefault("disable_prefill_cuda_graph", True)
    merged_args.setdefault("log_level", "info")
    formatted_dtype = _format_dtype(merged_args.get("dtype"))
    if formatted_dtype is None:
        merged_args.pop("dtype", None)
    else:
        merged_args["dtype"] = formatted_dtype

    if is_rl_weight_sync:
        _validate_attn_cp_size(merged_args)

    _apply_rl_speculative_guards(
        merged_args,
        valid_fields=valid_fields,
        sync_mtp=sync_mtp,
        is_rl_weight_sync=is_rl_weight_sync,
        will_offload=will_offload,
        log_info=log_info,
    )

    return merged_args


def build_srt_server_args(
    rollout: DictConfig,
    weight_reload: str | None,
    *,
    resume: bool,
    will_offload: bool,
    auto_trust_mm_hashes: bool,
    dist_port: int,
    log_info: Callable[[str], None],
) -> dict:
    """Build identical SRT runtime options in a worker or a preloaded interpreter."""
    from sglang.srt.server_args import ServerArgs

    from rlinf.config import torch_dtype_from_precision

    server_args_fields = get_server_args_fields(ServerArgs)
    use_cudagraph = not rollout.enforce_eager

    load_format = "dummy"  # dummy means randomize init weight
    if weight_reload == "sync":
        validate_weight_first_sync = rollout.get("validate_weight_first_sync", False)
        if resume:
            # validate_weight_first_sync compare hf weights with megatron weights,
            # and if resume_dir is enabled, hf weights can't equal to megatron's.
            validate_weight_first_sync = False
        if rollout.validate_weight or validate_weight_first_sync:
            load_format = "auto"
    else:
        load_format = "auto"

    sglang_cfg = rollout.sglang
    graph_batch_arg = (
        "cuda_graph_max_bs"
        if "cuda_graph_max_bs" in server_args_fields
        else "cuda_graph_max_bs_decode"
    )
    derived_args: dict[str, Any] = {
        "model_path": rollout.model.model_path,
        "trust_remote_code": rollout.model.trust_remote_code,
        "dtype": torch_dtype_from_precision(rollout.model.precision),
        "tp_size": rollout.tensor_parallel_size,
        "mem_fraction_static": rollout.gpu_memory_utilization,
        "max_running_requests": rollout.max_running_requests,
        "disable_cuda_graph": not use_cudagraph,
        "enable_memory_saver": use_cudagraph,
        graph_batch_arg: min(
            rollout.cuda_graph_max_bs,
            rollout.max_running_requests,
        ),
        "enable_torch_compile": sglang_cfg.use_torch_compile,
        "torch_compile_max_bs": min(
            sglang_cfg.torch_compile_max_bs,
            rollout.max_running_requests,
        ),
        "load_format": load_format,
        # sglang will only return text/output_ids when skip_tokenizer_init=False/True
        # text is not needed in RL training, so set to True can save time.
        "skip_tokenizer_init": not rollout.detokenize,
        "dist_init_addr": f"127.0.0.1:{dist_port}",
    }
    # Pure EP default when enable_ep_moe is set without an explicit ep_size.
    if sglang_cfg.get("ep_size") is None and sglang_cfg.get("enable_ep_moe", False):
        derived_args["ep_size"] = rollout.tensor_parallel_size
    if sglang_cfg.get("backend_type", "engine") == "server":
        # Skip sglang's HTTP warmup: the Engine backend never runs it,
        # and the cache state it leaves makes Server outputs differ from
        # Engine. Readiness is checked via /health.
        derived_args["skip_server_warmup"] = True

    server_args = build_server_args(
        derived_args=derived_args,
        sglang_cfg=sglang_cfg,
        valid_fields=server_args_fields,
        sync_mtp=bool(rollout.get("sync_mtp", False)),
        is_rl_weight_sync=weight_reload == "sync",
        will_offload=will_offload,
        auto_trust_mm_hashes=auto_trust_mm_hashes,
        log_info=log_info,
    )

    log_info(f"{server_args=}")
    return server_args
