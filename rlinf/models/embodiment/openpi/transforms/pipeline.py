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

from __future__ import annotations

import dataclasses
from typing import Any, Callable, Sequence

from rlinf.utils.logging import get_logger

logger = get_logger()


def extract_openpi_model_overrides(openpi_cfg: Any) -> dict[str, Any]:
    """Extract YAML ``openpi.*`` input overrides shared across SFT and eval."""
    from omegaconf import OmegaConf

    if openpi_cfg is None:
        return {}
    overrides: dict[str, Any] = {}
    discrete_state_input = OmegaConf.select(
        openpi_cfg, "discrete_state_input", default=None
    )
    if discrete_state_input is not None:
        overrides["discrete_state_input"] = bool(discrete_state_input)
    max_token_len = OmegaConf.select(openpi_cfg, "max_token_len", default=None)
    if max_token_len is not None:
        overrides["max_token_len"] = int(max_token_len)
    return overrides


def apply_openpi_model_overrides(
    upstream_model_config: Any,
    model_overrides: dict[str, Any] | None,
) -> Any:
    """Apply YAML ``openpi.*`` overrides onto an OpenPI ``TrainConfig.model``.

    Preserves non-default ``TrainConfig.model.max_token_len`` (for example,
    96 for ``pi0_robocasa365_pretrain_human300`` or 250 for ``pi05_dexjoco``)
    when YAML only carries the generic base-template default (48 for π₀, 200
    for π₀.₅).
    """
    if not model_overrides or not dataclasses.is_dataclass(upstream_model_config):
        return upstream_model_config
    valid_fields = {f.name for f in dataclasses.fields(upstream_model_config)}
    filtered: dict[str, Any] = {}
    for key, value in model_overrides.items():
        if key not in valid_fields:
            continue
        if key == "max_token_len":
            pi05 = bool(getattr(upstream_model_config, "pi05", False))
            template_default = 200 if pi05 else 48
            upstream_len = getattr(upstream_model_config, "max_token_len", None)
            if (
                upstream_len is not None
                and upstream_len != template_default
                and value == template_default
            ):
                continue
        filtered[key] = value
    if not filtered:
        return upstream_model_config
    return dataclasses.replace(upstream_model_config, **filtered)


def split_short_memory_transforms(
    input_transforms: Sequence,
) -> tuple[Callable, Callable]:
    """Keep frame transforms in order and tokenize only the current sample.

    The first stage retains the prompt for the second stage. Normalization and
    camera transforms run before this boundary without changing their order.
    """
    import openpi.transforms as transforms

    for index, transform in enumerate(input_transforms):
        if isinstance(
            transform, (transforms.TokenizePrompt, transforms.TokenizeFASTInputs)
        ):
            return (
                transforms.compose(input_transforms[:index]),
                transforms.compose(input_transforms[index:]),
            )
    raise ValueError("Short-memory input transforms require a prompt tokenizer.")


def norm_stats_path_from_data_kwargs(
    data_kwargs: dict[str, Any] | None,
) -> str | None:
    """Return ``openpi_data.norm_stats_path``, or ``None`` if it is unset."""
    if not data_kwargs:
        return None
    raw = data_kwargs.get("norm_stats_path")
    if raw is None:
        return None
    path = str(raw).strip()
    return path or None


def select_openpi_norm_stats(
    norm_stats: Any,
    *,
    norm_stats_path: str | None,
) -> Any:
    """Choose stats already loaded by OpenPI ``DataConfigFactory.create``.

    An explicit ``norm_stats_path`` must resolve; otherwise warn and keep the
    OpenPI default (``None`` skips ``Normalize``).
    """
    if not norm_stats_path:
        logger.warning(
            "openpi: actor.model.openpi_data.norm_stats_path is empty; "
            "loading norm stats with the OpenPI default "
            "({assets_dir}/{asset_id}/norm_stats.json from the TrainConfig)."
        )
        return norm_stats
    if norm_stats is None:
        raise FileNotFoundError(
            "openpi: norm_stats not found at "
            f"{norm_stats_path}. Set openpi_data.norm_stats_path to a valid "
            "norm_stats.json file or directory."
        )
    return norm_stats


def build_openpi_transforms(
    model_path: str,
    config_name: str,
    data_kwargs: dict[str, Any] | None = None,
    model_overrides: dict[str, Any] | None = None,
    *,
    action_env_dim: int | None = None,
    use_model_path_assets: bool = True,
) -> tuple[Sequence, Sequence]:
    """Build ``(input_transforms, output_transforms)`` for ``config_name``.

    Returns two lists ready for
    :func:`rlinf.data.datasets.openpi.transform_fn.compose`:

    * input:  ``[InjectDefaultPrompt(None), *data.inputs, Normalize, *model.inputs]``
    * output: ``[*model.outputs, Unnormalize, *data.outputs]``

    Set ``data_kwargs["norm_stats_path"]`` (YAML ``openpi_data.norm_stats_path``)
    to pin the stats file. When it is empty, OpenPI loads
    ``{assets_dir}/{asset_id}/norm_stats.json`` from the TrainConfig (after
    ``model_path`` is applied) and missing files skip normalization.

    A data factory can bind its ``action_dim`` field to ``action_env_dim`` with
    ``bind_env_action_dim`` field metadata. Data-owned normalizers replace
    the default OpenPI normalization stage.

    Set ``use_model_path_assets=False`` for extra per-env pipelines so they do
    not inherit the shared checkpoint's norm stats.
    """
    import openpi.transforms as transforms

    from rlinf.models.embodiment.openpi.dataconfig import get_openpi_config

    resolved_model_path = (
        str(model_path) if use_model_path_assets and model_path else None
    )
    train_config = get_openpi_config(
        config_name,
        model_path=resolved_model_path,
        data_kwargs=data_kwargs,
    )
    data_factory = train_config.data
    if (
        action_env_dim is not None
        and dataclasses.is_dataclass(data_factory)
        and any(
            field.name == "action_dim" and field.metadata.get("bind_env_action_dim")
            for field in dataclasses.fields(data_factory)
        )
    ):
        if action_env_dim <= 0:
            raise ValueError(
                f"Expected a positive action_env_dim, got {action_env_dim}"
            )
        if (
            data_factory.action_dim is not None
            and int(data_factory.action_dim) != action_env_dim
        ):
            raise ValueError(
                f"Expected data action_dim={action_env_dim}, got {data_factory.action_dim}"
            )
        if data_factory.action_dim is None:
            data_factory = dataclasses.replace(data_factory, action_dim=action_env_dim)
    upstream_model_config = apply_openpi_model_overrides(
        train_config.model, model_overrides
    )
    data_config = data_factory.create(train_config.assets_dirs, upstream_model_config)
    has_input_normalizer = any(
        isinstance(transform, transforms.Normalize)
        for transform in data_config.data_transforms.inputs
    )
    has_output_normalizer = any(
        isinstance(transform, transforms.Unnormalize)
        for transform in data_config.data_transforms.outputs
    )
    norm_stats = (
        None
        if has_input_normalizer and has_output_normalizer
        else select_openpi_norm_stats(
            data_config.norm_stats,
            norm_stats_path=norm_stats_path_from_data_kwargs(data_kwargs),
        )
    )
    input_normalizers = (
        []
        if has_input_normalizer
        else [
            transforms.Normalize(
                norm_stats, use_quantiles=data_config.use_quantile_norm
            )
        ]
    )
    output_normalizers = (
        []
        if has_output_normalizer
        else [
            transforms.Unnormalize(
                norm_stats, use_quantiles=data_config.use_quantile_norm
            )
        ]
    )
    input_transforms = [
        transforms.InjectDefaultPrompt(None),
        *data_config.data_transforms.inputs,
        *input_normalizers,
        *data_config.model_transforms.inputs,
    ]
    output_transforms = [
        *data_config.model_transforms.outputs,
        *output_normalizers,
        *data_config.data_transforms.outputs,
    ]
    return input_transforms, output_transforms
