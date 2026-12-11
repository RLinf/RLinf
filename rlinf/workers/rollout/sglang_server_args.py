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

"""Helpers for SGLang ``ServerArgs`` passthrough, env resolution, and RL MTP guards.

Kept free of top-level optional imports (such as ``sglang`` or ``msgspec``) so
``rlinf.config`` and CPU-only unit tests can import it without SGLang installed.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping
from typing import Any, Optional

from omegaconf import DictConfig, OmegaConf

# RLinf-owned keys under rollout.sglang that are not SGLang ServerArgs fields.
_RLINF_CONTROL_KEYS: frozenset[str] = frozenset(
    {
        "backend_type",
        "serving_mode",
        "server",
        "enable_ep_moe",
        "use_torch_compile",
        "env",
    }
)

# Runtime-owned ServerArgs fields managed by RLinf's launcher and sync lifecycle.
_MANAGED_SERVER_ARG_KEYS: frozenset[str] = frozenset(
    {
        "host",
        "port",
        "dist_init_addr",
        "nnodes",
        "node_rank",
        "load_format",
        "skip_server_warmup",
    }
)

# ServerArgs fields owned by a differently named RLinf config key.
_FIRST_CLASS_OWNERS: dict[str, str] = {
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

_SESSION_MANAGED_ENV_KEY: str = "SGLANG_TIMEOUT_KEEP_ALIVE"
_MEDIA_REQUEST_TIMEOUT_ENV_KEY: str = "REQUEST_TIMEOUT"
_DEFAULT_SESSION_MEDIA_REQUEST_TIMEOUT_S: str = "30"
_MM_AVOID_RETOKENIZE_ENV_KEY: str = "SGLANG_MM_AVOID_RETOKENIZE"

_UNBIASED_SPECULATIVE_THRESHOLD_KEYS: tuple[str, ...] = (
    "speculative_accept_threshold_single",
    "speculative_accept_threshold_acc",
)


def _noop_log(_message: str) -> None:
    """Default no-op logger callback."""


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
    for key in plain_cfg:
        if not isinstance(key, str):
            raise ValueError(
                f"rollout.sglang keys must be strings, got {type(key).__name__} ({key!r})."
            )
        if key in _MANAGED_SERVER_ARG_KEYS:
            raise ValueError(
                f"rollout.sglang must not set RLinf-managed field {key!r}."
            )
        owner = _FIRST_CLASS_OWNERS.get(key)
        if owner is not None:
            raise ValueError(
                f"rollout.sglang must not set {key!r}; configure {owner!r} instead."
            )


def _is_speculative_enabled(algorithm: Any) -> bool:
    """Return whether ``speculative_algorithm`` enables speculative decoding."""
    return algorithm is not None and str(algorithm).upper() != "NONE"


def _apply_rl_speculative_guards(
    merged_args: dict[str, Any],
    *,
    valid_fields: set[str],
    sync_mtp: bool,
    is_rl_weight_sync: bool,
    log_info: Callable[[str], None],
) -> None:
    """Enforce RL speculative-decoding invariants on ``merged_args`` in place."""
    if not is_rl_weight_sync or not _is_speculative_enabled(
        merged_args.get("speculative_algorithm")
    ):
        return

    for threshold_key in _UNBIASED_SPECULATIVE_THRESHOLD_KEYS:
        threshold_value = merged_args.get(threshold_key)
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

    if sync_mtp:
        return

    draft_load_format = merged_args.get("speculative_draft_load_format")
    if draft_load_format == "dummy":
        raise ValueError(
            "Speculative decoding with weight_reload='sync' and rollout.sync_mtp=False "
            "cannot use speculative_draft_load_format='dummy' because unsynced draft "
            "weights would stay randomly initialized."
        )
    if merged_args.get("load_format") == "dummy" and draft_load_format is None:
        if valid_fields and "speculative_draft_load_format" in valid_fields:
            merged_args["speculative_draft_load_format"] = "auto"
            log_info(
                "Speculative decoding with load_format='dummy' and rollout.sync_mtp=False: "
                "setting speculative_draft_load_format='auto' to load draft weights from "
                "checkpoint while keeping dummy target init."
            )
        else:
            merged_args["load_format"] = "auto"
            log_info(
                "Speculative decoding with load_format='dummy' and rollout.sync_mtp=False: "
                "installed SGLang lacks speculative_draft_load_format; falling back to "
                "load_format='auto' so draft weights load from checkpoint."
            )

    if merged_args.get("enable_memory_saver", False) and not merged_args.get(
        "enable_weights_cpu_backup", False
    ):
        draft_cpu_backup = merged_args.get("enable_draft_weights_cpu_backup")
        if draft_cpu_backup is False:
            raise ValueError(
                "Speculative decoding with enable_memory_saver=True and "
                "rollout.sync_mtp=False cannot disable enable_draft_weights_cpu_backup "
                "unless enable_weights_cpu_backup=True; release/resume would lose "
                "unsynced draft weights."
            )
        if not draft_cpu_backup:
            if not valid_fields or "enable_draft_weights_cpu_backup" in valid_fields:
                merged_args["enable_draft_weights_cpu_backup"] = True
                log_info(
                    "Speculative decoding with enable_memory_saver=True and "
                    "rollout.sync_mtp=False: enabling enable_draft_weights_cpu_backup=True "
                    "to preserve unsynced draft weights across release/resume."
                )
            else:
                raise ValueError(
                    "Speculative decoding with enable_memory_saver=True and "
                    "rollout.sync_mtp=False requires enable_draft_weights_cpu_backup "
                    "support in SGLang so draft weights survive release/resume."
                )


def get_server_args_fields(server_args_cls: Any) -> set[str]:
    """Return valid ``ServerArgs`` field names across SGLang versions.

    Supports both ``dataclass`` (SGLang <=0.5.19) and ``msgspec.Struct``
    (SGLang 0.5.22+). Returns an empty set for Sphinx autodoc mocks.

    Args:
        server_args_cls: Imported SGLang ``ServerArgs`` class.

    Returns:
        Set of field names accepted by ``server_args_cls``.
    """
    if dataclasses.is_dataclass(server_args_cls):
        return {field.name for field in dataclasses.fields(server_args_cls)}
    struct_fields = getattr(server_args_cls, "__struct_fields__", None)
    if struct_fields is not None:
        return set(struct_fields)
    return set()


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
        ValueError: If keys or values are not strings, ``env_cfg`` is non-empty
            under ``backend_type='engine'``, or ``SGLANG_TIMEOUT_KEEP_ALIVE`` is
            set while ``session_server.enable`` owns it.
    """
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
    if plain_env and backend_type != "server":
        raise ValueError(
            "rollout.sglang.env is only supported with rollout.sglang.backend_type='server', "
            f"got backend_type={backend_type!r} with keys {sorted(plain_env)}."
        )
    if session_server_enabled and _SESSION_MANAGED_ENV_KEY in plain_env:
        raise ValueError(
            f"rollout.sglang.env must not set {_SESSION_MANAGED_ENV_KEY!r} when "
            "session_server.enable is true; configure "
            "session_server.engine_keep_alive_s instead."
        )
    return plain_env


def validate_sglang_config(
    sglang_cfg: Any,
    *,
    session_server_enabled: bool = False,
) -> None:
    """Validate ``rollout.sglang`` keys and ``env`` at the config boundary.

    Unknown ``ServerArgs`` field checks run later in ``build_server_args`` once
    the worker imports SGLang. ``serving_mode='embodied'`` uses its own worker
    schema, so ``SGLangWorker`` key conflict checks are skipped for it.

    Args:
        sglang_cfg: Configured ``rollout.sglang`` mapping.
        session_server_enabled: Whether ``session_server.enable`` is active.
    """
    plain_cfg = _to_plain_mapping(sglang_cfg, config_path="rollout.sglang")
    validate_env(
        plain_cfg.get("env"),
        backend_type=plain_cfg.get("backend_type", "engine"),
        session_server_enabled=session_server_enabled,
    )
    if plain_cfg.get("serving_mode") != "embodied":
        _check_reserved_keys(plain_cfg)


def resolve_extra_env(
    sglang_cfg: Optional[Mapping[str, Any] | DictConfig],
    *,
    session_server_enabled: bool = False,
    engine_keep_alive_s: Optional[int] = None,
    server_type: str = "srt",
) -> Optional[dict[str, str]]:
    """Build subprocess environment overrides for ``SGLangServerProcess``.

    Args:
        sglang_cfg: Configured ``rollout.sglang`` mapping or ``None``.
        session_server_enabled: Whether ``session_server.enable`` is active.
        engine_keep_alive_s: Keep-alive seconds when ``session_server_enabled``
            is true.
        server_type: Native server runtime, ``"srt"`` or ``"embodied"``.

    Returns:
        Environment overrides to apply inside the spawned server child, or
        ``None`` when empty.
    """
    raw_env = None if sglang_cfg is None else sglang_cfg.get("env", None)
    resolved_env = validate_env(
        raw_env,
        backend_type="server",
        session_server_enabled=session_server_enabled,
    )
    if session_server_enabled:
        if engine_keep_alive_s is None:
            raise ValueError(
                "engine_keep_alive_s is required when session_server_enabled is true."
            )
        resolved_env[_SESSION_MANAGED_ENV_KEY] = str(engine_keep_alive_s)
        if server_type == "srt":
            # SGLang's get_image_bytes() defaults REQUEST_TIMEOUT to 3 s, which can
            # time out on a rare /media/<sha256> fallback fetch if the session
            # server is briefly busy parsing a large response or running GC.
            resolved_env.setdefault(
                _MEDIA_REQUEST_TIMEOUT_ENV_KEY, _DEFAULT_SESSION_MEDIA_REQUEST_TIMEOUT_S
            )
            # Preserve caller-supplied token IDs (TITO multimodal mode) even if
            # SGLang's uncached multimodal preprocessing fallback executes instead
            # of the cached compose_image_artifacts fast path.
            resolved_env.setdefault(_MM_AVOID_RETOKENIZE_ENV_KEY, "1")
    return resolved_env or None


def build_server_args(
    *,
    base_args: Mapping[str, Any],
    cuda_graph_max_bs: int,
    version_dependent_defaults: Mapping[str, Any],
    sglang_cfg: Mapping[str, Any] | DictConfig,
    valid_fields: set[str],
    sync_mtp: bool,
    is_rl_weight_sync: bool,
    log_info: Callable[[str], None] = _noop_log,
) -> dict[str, Any]:
    """Assemble and validate pure-dict ``ServerArgs`` kwargs for ``SGLangWorker``.

    Forwards all non-control keys under ``rollout.sglang`` directly to SGLang
    ``ServerArgs`` and returns a plain dictionary so the backend instantiates
    ``ServerArgs`` only once at startup.

    Args:
        base_args: RLinf-derived ``ServerArgs`` fields.
        cuda_graph_max_bs: Effective CUDA graph max batch size, mapped to
            ``cuda_graph_max_bs_decode`` on SGLang versions that renamed it.
        version_dependent_defaults: Optional RLinf defaults forwarded only when
            defined by the installed ``ServerArgs``.
        sglang_cfg: Configured ``rollout.sglang`` mapping.
        valid_fields: Valid field names of the installed ``ServerArgs`` class.
            An empty set skips unknown-field validation (e.g. Sphinx mocks).
        sync_mtp: Whether actor weight sync updates MTP draft weights.
        is_rl_weight_sync: Whether ``weight_reload == 'sync'``.
        log_info: Info logger callback.

    Returns:
        Validated ``ServerArgs`` kwargs dictionary.

    Raises:
        ValueError: On reserved/first-class conflicts, unknown ``ServerArgs``
            fields explicitly set under ``rollout.sglang``, or RL speculative
            safety-guard violations.
    """
    plain_cfg = _to_plain_mapping(sglang_cfg, config_path="rollout.sglang")
    _check_reserved_keys(plain_cfg)

    passthrough_items = {
        key: value for key, value in plain_cfg.items() if key not in _RLINF_CONTROL_KEYS
    }
    if valid_fields:
        unknown_keys = sorted(
            key for key in passthrough_items if key not in valid_fields
        )
        if unknown_keys:
            raise ValueError(
                f"Unknown SGLang ServerArgs field(s) in rollout.sglang: {unknown_keys}."
            )

    merged_args: dict[str, Any] = dict(base_args)
    if valid_fields and "cuda_graph_max_bs_decode" in valid_fields:
        merged_args["cuda_graph_max_bs_decode"] = cuda_graph_max_bs
    else:
        merged_args["cuda_graph_max_bs"] = cuda_graph_max_bs

    for field_name, field_value in version_dependent_defaults.items():
        if not valid_fields or field_name in valid_fields:
            merged_args[field_name] = field_value

    for field_name, field_value in passthrough_items.items():
        if field_value is None or field_name in base_args:
            continue
        merged_args[field_name] = field_value

    merged_args.setdefault("log_level", "info")
    merged_args["dtype"] = _format_dtype(merged_args.get("dtype"))

    _apply_rl_speculative_guards(
        merged_args,
        valid_fields=valid_fields,
        sync_mtp=sync_mtp,
        is_rl_weight_sync=is_rl_weight_sync,
        log_info=log_info,
    )

    return merged_args
