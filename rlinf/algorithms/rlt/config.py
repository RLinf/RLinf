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

"""Config helpers for the prefix off-policy runtime."""

from typing import Any

from omegaconf import OmegaConf

PREFIX_OFF_POLICY_LOSS_TYPE = "prefix_off_policy"
RLT_EXACT_LOSS_TYPES = frozenset(
    {
        PREFIX_OFF_POLICY_LOSS_TYPE,
        "rlt",
        "flex_rlt",
    }
)
RLT_LOSS_PREFIXES = ("rlt_", "flex_rlt_")


def parse_rlt_loss_type(loss_type: Any) -> tuple[bool, str | None]:
    """Parse an off-policy RLT / FlexRLT / prefix ``loss_type``.

    Supported forms:
    - ``"rlt_<algo>"`` (e.g. ``"rlt_ac"``, ``"rlt_td3"``) -> ``(True, "<algo>")``
    - ``"flex_rlt_<algo>"`` (e.g. ``"flex_rlt_td3"``) -> ``(True, "<algo>")``
    - ``"rlt"``, ``"flex_rlt"``, ``"prefix_off_policy"`` -> ``(True, None)``
      (algorithm name is then read from ``algorithm.name``)
    """
    if loss_type is None:
        return False, None
    normalized = str(loss_type).strip().lower()
    if not normalized:
        return False, None
    if normalized in RLT_EXACT_LOSS_TYPES:
        return True, None
    for prefix in RLT_LOSS_PREFIXES:
        if normalized.startswith(prefix):
            suffix = normalized[len(prefix) :]
            if suffix:
                return True, suffix
    return False, None


def is_rlt_loss(loss_type: Any) -> bool:
    """Return whether a config selects the unified RLT / FlexRLT runtime."""
    return parse_rlt_loss_type(loss_type)[0]


def resolve_rlt_algorithm_name(cfg: Any) -> str:
    """Resolve the registered algorithm name from ``loss_type`` and/or ``algorithm.name``."""
    algo_cfg = (
        cfg.get("algorithm", {})
        if hasattr(cfg, "get")
        else getattr(cfg, "algorithm", {})
    )
    loss_type = (
        algo_cfg.get("loss_type", None)
        if hasattr(algo_cfg, "get")
        else getattr(algo_cfg, "loss_type", None)
    )
    raw_name = (
        algo_cfg.get("name", None)
        if hasattr(algo_cfg, "get")
        else getattr(algo_cfg, "name", None)
    )
    configured_name = str(raw_name).strip().lower() if raw_name is not None else ""

    _, inferred_name = parse_rlt_loss_type(loss_type)
    if inferred_name is not None:
        if configured_name and configured_name != inferred_name:
            raise ValueError(
                f"algorithm.loss_type={loss_type!r} implies algorithm name "
                f"{inferred_name!r}, which conflicts with "
                f"algorithm.name={configured_name!r}."
            )
        return inferred_name
    if configured_name:
        return configured_name
    raise ValueError(
        f"algorithm.name is required when algorithm.loss_type={loss_type!r} "
        "(or use a suffixed loss_type such as 'rlt_ac', 'rlt_td3', or 'flex_rlt_td3')."
    )


def is_gate_trace_enabled(cfg: Any) -> bool:
    """Return whether rollout diagnostics are collected for gate calibration."""
    return bool(
        OmegaConf.select(cfg, "algorithm.rlt_gate_calibration.enable", default=False)
    )
