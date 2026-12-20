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

"""Resolve teleoperation devices from an environment configuration.

``teleop`` accepts a device name or an ordered list of devices with options::

    teleop:
      - {gello_joint: {port: /dev/left,  drives: left}}
      - {gello_joint: {port: /dev/right, drives: right}}

Legacy keys still select one device and emit a deprecation warning. Device
compatibility is validated before the environment opens hardware.
"""

from __future__ import annotations

import warnings
from typing import Any, Mapping, Optional, Sequence

from rlinf.robotics.parts.teleop import TeleopDevice

#: Selection that leaves control with the policy.
NO_DEVICE = "none"


def _legacy_selection(cfg: Mapping[str, Any]) -> tuple[Optional[str], list[str]]:
    """Return the device the retired booleans select, and which were present."""
    legacy_flags = TeleopDevice.legacy_flags()
    present = [flag for flag in legacy_flags if flag in cfg]
    enabled = [flag for flag in present if bool(cfg[flag])]

    if len(enabled) > 1:
        raise ValueError(
            "Only one teleop device can be active at a time, but "
            f"{', '.join(sorted(enabled))} are all enabled. Replace them with a "
            f"single 'teleop_device: {legacy_flags[enabled[0]]}'."
        )
    if not present:
        return None, []
    return (legacy_flags[enabled[0]] if enabled else NO_DEVICE), present


def resolve_teleop_device(
    cfg: Mapping[str, Any],
    *,
    supported: Sequence[str],
    default: str = NO_DEVICE,
) -> str:
    """Return the teleop device this env config selects.

    Args:
        cfg: The env config section, e.g. ``env.eval``.
        supported: Device names supported by this environment.
        default: Device to use when the configuration omits a selection.

    Raises:
        ValueError: If the config names an unsupported device, enables more than
            one of the retired booleans, or sets ``teleop_device`` and a retired
            boolean that disagree with each other.
    """
    declared = cfg.get("teleop_device")
    legacy, legacy_present = _legacy_selection(cfg)

    if declared is not None and legacy_present:
        # Reject conflicting legacy and current selections.
        if legacy != str(declared):
            raise ValueError(
                f"This env config sets 'teleop_device: {declared}' and also "
                f"{', '.join(sorted(legacy_present))}, which select "
                f"'{legacy}'. Remove the retired flags; they are ignored in a "
                "future release and cannot be reconciled here."
            )
        warnings.warn(
            f"'{', '.join(sorted(legacy_present))}' is retired and redundant "
            f"alongside 'teleop_device: {declared}'. Remove the old flags.",
            DeprecationWarning,
            stacklevel=2,
        )

    if declared is not None:
        if not legacy_present:
            warnings.warn(
                "'teleop_device' is retired. Use 'teleop', which also takes a "
                "list when several devices divide the robot between them.",
                DeprecationWarning,
                stacklevel=2,
            )
        device = str(declared)
    elif legacy is not None:
        warnings.warn(
            f"'{', '.join(sorted(legacy_present))}' is retired. Use "
            f"'teleop_device: {legacy}' instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        device = legacy
    else:
        device = default

    allowed = {*supported, NO_DEVICE}
    if device not in allowed:
        raise ValueError(
            f"Unsupported teleop device {device!r} for this environment. "
            f"Supported: {', '.join(sorted(allowed))}."
        )
    return device


def _entry(item: Any) -> tuple[str, Any]:
    """Normalize one device name or single-key options mapping."""
    if isinstance(item, str):
        return item, item
    try:
        pairs = list(dict(item).items())
    except (TypeError, ValueError):
        pairs = []
    if len(pairs) != 1:
        raise ValueError(
            "Each 'teleop' entry is a device name, or a mapping of one name to "
            f"its options, e.g. {{gello_joint: {{drives: left}}}}. Got {item!r}."
        )
    name, options = pairs[0]
    return str(name), {str(name): dict(options or {})}


def resolve_teleop_devices(
    cfg: Mapping[str, Any],
    *,
    supported: Sequence[str],
    default: str = NO_DEVICE,
) -> list[Any]:
    """Return the teleop entries this env config selects, in order.

    Args:
        cfg: The env config section, e.g. ``env.eval``.
        supported: Device names this env stack can drive.
        default: Device to use when the configuration omits a selection.

    Returns:
        Bare names and single-key option mappings, ready for the group builder.
        An empty list when control remains with the policy.

    Raises:
        ValueError: If ``teleop`` is empty, holds a malformed entry, names a
            device this env cannot drive, or is combined with ``teleop_device``
            or a retired boolean, which would leave two answers to one question.
    """
    declared = cfg.get("teleop")
    if declared is None:
        device = resolve_teleop_device(cfg, supported=supported, default=default)
        return [] if device == NO_DEVICE else [device]

    # The current key supersedes legacy keys inherited through config layering.
    superseded = [
        key for key in ("teleop_device", *TeleopDevice.legacy_flags()) if key in cfg
    ]
    if superseded:
        warnings.warn(
            f"'teleop' supersedes {', '.join(sorted(superseded))} in this env "
            "config. Remove the older keys.",
            DeprecationWarning,
            stacklevel=2,
        )

    items = [declared] if isinstance(declared, str) else list(declared)
    if not items:
        raise ValueError(
            "'teleop' is empty. Remove the key, or set 'teleop_device: none' to "
            "leave the policy in control."
        )

    entries = [_entry(item) for item in items]
    names = [name for name, _ in entries]

    if NO_DEVICE in names:
        if len(names) > 1:
            raise ValueError(
                f"'teleop' lists {NO_DEVICE!r} alongside {sorted(set(names) - {NO_DEVICE})}. "
                f"{NO_DEVICE!r} disables intervention and cannot share the "
                "list with a device."
            )
        return []

    allowed = set(supported)
    unsupported = sorted({name for name in names if name not in allowed})
    if unsupported:
        raise ValueError(
            f"Unsupported teleop device(s) {', '.join(repr(n) for n in unsupported)} "
            f"for this environment. Supported: {', '.join(sorted(allowed))}."
        )

    # Repeated names may target different robot branches.
    return [entry for _, entry in entries]


def is_toggle_spacemouse(entry: str | Mapping[str, Any]) -> bool:
    """Check whether a resolved SpaceMouse entry enables button takeover."""
    return (
        isinstance(entry, Mapping)
        and entry.get("spacemouse", {}).get("toggle_intervention") is True
    )


def validate_smooth_intervention(cfg: Mapping[str, Any]) -> None:
    """Check that the teleop stack can supply actions while inference is paused."""
    devices = resolve_teleop_devices(cfg, supported=TeleopDevice.names())
    names = [d if isinstance(d, str) else next(iter(d)) for d in devices]
    if names == ["so101_leader"]:
        if cfg.get("so101_episode_wrapper") != "hg_dagger":
            raise ValueError(
                "smooth_intervene with SO-101 leader requires "
                "env.train.so101_episode_wrapper=hg_dagger"
            )
    elif names == ["spacemouse"]:
        if not is_toggle_spacemouse(devices[0]):
            raise ValueError(
                "smooth_intervene with spacemouse requires toggle_intervention=true"
            )
    elif not names or any(name != "pico" for name in names):
        raise ValueError(
            "smooth_intervene requires PICO teleop, a toggle-enabled SpaceMouse or one SO-101 leader "
            f"with the hg_dagger episode wrapper, got {names!r}"
        )
