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

"""Glove acquisition, retargeting, and bounded hand commands."""

from __future__ import annotations

import os
from types import MappingProxyType
from typing import Any, Mapping, Optional

import numpy as np

from ...actions import ActionKind
from ..base import Features, Observation
from .base import TeleopAction, TeleopDevice

_DEXHAND_REQUIREMENT = "RLinf-dexterous-hands[glove]>=0.2.0"


def _require_dexhand_pipeline() -> None:
    """Fail clearly when ``rlinf_dexhand`` is missing or predates the pipeline."""
    try:
        import rlinf_dexhand.glove.driver  # noqa: F401
        import rlinf_dexhand.pipeline  # noqa: F401
        from rlinf_dexhand.glove import GloveExpert  # noqa: F401
    except ModuleNotFoundError as error:
        if not (error.name or "").startswith("rlinf_dexhand"):
            raise
        raise ImportError(
            f"The glove pipeline requires {_DEXHAND_REQUIREMENT}; "
            f'run: uv pip install "{_DEXHAND_REQUIREMENT}"'
        ) from error


@TeleopDevice.register("glove")
class Glove(TeleopDevice):
    """Retarget glove samples to normalized hand commands.

    ``pipeline_config`` is a YAML path or mapping with independent ``glove``,
    ``retargeting``, and ``hand`` sections from RLinf-dexterous-hands. The driver
    owns acquisition; the retargeter maps samples to a validated HandSpec.
    ``joint_lower_limits`` and ``joint_upper_limits`` are normalized per-joint
    bounds. ``max_delta_per_step`` limits each command change. ``release_behavior``
    selects a held command or policy control. Takeover after policy control uses
    measured ``hand_state``; relative takeover starts with zero glove delta.
    Targets, limits, ``hand_state`` and ``hand_reset_pose`` are normalized hand
    commands; the emitted action is divided by context ``hand_action_scale``.

    Acquisition runs in ``rlinf_dexhand``'s ``GloveExpert``, which keeps the
    last valid target across dropped frames and reopens the port after a
    serial disconnect. While the glove link is down the hand command holds,
    and the first frame after it recovers re-zeroes the relative baseline.
    """

    PRODUCES = {"hand": ActionKind.HAND}
    APPLIES_WHILE_IDLE = True

    def __init__(
        self,
        pipeline_config: str | os.PathLike[str] | Mapping[str, Any] | None = None,
        frequency: float = 60,
        joint_lower_limits: Optional[list[float]] = None,
        joint_upper_limits: Optional[list[float]] = None,
        max_delta_per_step: float = float("inf"),
        release_behavior: str = "hold",
        intervention_mode: str = "relative",
    ) -> None:
        if isinstance(frequency, bool) or not np.isfinite(frequency) or frequency <= 0:
            raise ValueError(
                f"Glove frequency must be positive and finite, got {frequency!r}"
            )
        if (
            isinstance(max_delta_per_step, bool)
            or np.isnan(max_delta_per_step)
            or max_delta_per_step <= 0
        ):
            raise ValueError(
                f"max_delta_per_step must be positive, got {max_delta_per_step!r}"
            )
        if release_behavior not in ("hold", "policy"):
            raise ValueError(
                f"release_behavior must be 'hold' or 'policy', got {release_behavior!r}"
            )
        if intervention_mode not in ("relative", "absolute"):
            raise ValueError(
                "intervention_mode must be 'relative' or 'absolute', "
                f"got {intervention_mode!r}"
            )
        self._pipeline_config = pipeline_config
        self._frequency = frequency
        self._lower = np.asarray(
            joint_lower_limits if joint_lower_limits is not None else np.zeros(6),
            dtype=float,
        )
        self._upper = np.asarray(
            joint_upper_limits if joint_upper_limits is not None else np.ones(6),
            dtype=float,
        )
        if (
            self._lower.shape != (6,)
            or self._upper.shape != (6,)
            or not np.isfinite(self._lower).all()
            or not np.isfinite(self._upper).all()
            or np.any(self._lower < 0)
            or np.any(self._upper > 1)
            or np.any(self._lower > self._upper)
        ):
            raise ValueError(
                "Joint limits must be six finite normalized bounds with lower <= upper"
            )
        self._max_delta = max_delta_per_step
        self._mode = intervention_mode
        self.APPLIES_WHILE_IDLE = release_behavior == "hold"
        self._baseline: Optional[np.ndarray] = None
        self._commanded = np.zeros(6, dtype=np.float64)
        self._base = self._commanded.copy()
        self._rebaseline = False
        self._generation: Optional[int] = None
        self._was_active = False

    @classmethod
    def from_config(
        cls, cfg: Mapping[str, Any], options: Mapping[str, Any], facts: Any
    ) -> Any:
        """Merge ``glove_config`` with the per-device teleop options."""
        from .group import TeleopEntry

        settings = dict(cfg.get("glove_config") or {})
        settings.update(options)
        drives = settings.pop("drives", None)
        return TeleopEntry(cls(**settings), drives=drives)

    @staticmethod
    def _plain_value(value: Any) -> Any:
        if isinstance(value, Mapping):
            return {str(k): Glove._plain_value(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [Glove._plain_value(item) for item in value]
        return value

    def _load_pipeline_config(self) -> dict[str, Any]:
        from rlinf_dexhand.pipeline import load_config, validate_config

        if self._pipeline_config is None:
            raise ValueError(
                "glove_config.pipeline_config must specify glove, retargeting, and hand sections"
            )
        if isinstance(self._pipeline_config, (str, os.PathLike)):
            config = load_config(os.fspath(self._pipeline_config))
        elif isinstance(self._pipeline_config, Mapping):
            config = self._plain_value(self._pipeline_config)
        else:
            raise ValueError(
                "pipeline_config must be a YAML path or mapping, "
                f"got {type(self._pipeline_config).__name__}"
            )
        validate_config(config)
        return config

    @staticmethod
    def _check_spec(spec: Any, config: Mapping[str, Any]) -> None:
        if (
            spec.hand_type != "ruiyanhand"
            or spec.unit != "normalized"
            or spec.action_dim != 6
            or spec.side != config["hand"]["side"]
            or spec.hand_type != config["hand"]["type"]
        ):
            raise ValueError(
                "Glove target must match the normalized six-joint Ruiyan hand "
                f"specification, got hand_type={spec.hand_type!r}, "
                f"side={spec.side!r}, unit={spec.unit!r}, action_dim={spec.action_dim}"
            )

    def _open(self) -> Any:
        _require_dexhand_pipeline()
        from rlinf_dexhand.glove import GloveExpert

        config = self._load_pipeline_config()
        reader = GloveExpert(pipeline_config=config, frequency=self._frequency)
        try:
            self._check_spec(reader.retargeter.spec, config)
            reader.get_target()  # Wait for the first valid frame.
        except BaseException:
            reader.close()
            raise
        return reader

    @property
    def observation_features(self) -> Features:
        """Return normalized retargeted finger positions and glove link health."""
        return {
            "angles": {"shape": (6,), "dtype": "float32"},
            "connected": {"shape": (), "dtype": "bool"},
            "generation": {"shape": (), "dtype": "int64"},
        }

    def get_observation(self) -> Observation:
        """Read the latest valid target and link health without serial I/O."""
        state = self._device.get_state()
        return {
            "angles": np.asarray(state.target.values, dtype=np.float32).copy(),
            "connected": bool(state.connected),
            "generation": int(state.generation),
        }

    def on_reset(self, context: Mapping[str, Any] = MappingProxyType({})) -> None:
        """Synchronize with post-reset measured feedback when available."""
        start = context.get("hand_state")
        if start is None:
            start = context.get("hand_reset_pose", np.zeros(6))
        self._commanded = self._feedback(start)
        self._base = self._commanded.copy()
        self._baseline = None
        self._rebaseline = False
        self._was_active = False

    @staticmethod
    def _feedback(value: Any) -> np.ndarray:
        measured = np.asarray(value, dtype=np.float64)
        if measured.shape != (6,) or not np.isfinite(measured).all():
            raise ValueError("Expected six finite measured hand positions")
        return measured.copy()

    def _measured(self, context: Mapping[str, Any]) -> np.ndarray:
        if "hand_state" not in context:
            raise ValueError(
                "Policy takeover requires measured 'hand_state' in context, "
                f"got keys {sorted(context)}"
            )
        return self._feedback(context["hand_state"])

    def rebaseline(self) -> None:
        """Re-zero the next glove sample against the current hand command."""
        self._rebaseline = True

    def action(
        self, reading: Mapping[str, Any], context: Mapping[str, Any]
    ) -> TeleopAction:
        """Bound hand motion and synchronize each control takeover."""
        angles = self._feedback(reading["angles"])
        active = bool(context.get("hand_driving", False))
        connected = bool(reading.get("connected", True))
        generation = reading.get("generation")
        if not connected or generation != self._generation:
            # A cached or post-reconnect sample is not operator motion.
            self._baseline = None
        self._generation = generation
        if not self.APPLIES_WHILE_IDLE and active and not self._was_active:
            # The policy may have moved the hand since the last takeover, so
            # start from the measured pose even if the glove has no frame yet.
            self._commanded = self._measured(context)
            self._base = self._commanded.copy()
        self._was_active = active
        if active and connected:
            if (
                self._rebaseline
                or self._baseline is None
                or context.get("hand_rebaseline", False)
            ):
                if not self.APPLIES_WHILE_IDLE:
                    self._commanded = self._measured(context)
                self._baseline = angles.copy()
                self._base = self._commanded.copy()
                self._rebaseline = False
            target = (
                angles
                if self._mode == "absolute"
                else self._base + angles - self._baseline
            )
            target = np.clip(target, self._lower, self._upper)
            self._commanded += np.clip(
                target - self._commanded, -self._max_delta, self._max_delta
            )
            self._commanded = np.clip(self._commanded, self._lower, self._upper)
        elif not active:
            self._baseline = None
            if not self.APPLIES_WHILE_IDLE:
                return TeleopAction(parts={}, driving=False)
        # The env multiplies hand actions by hand_action_scale.
        scale = float(context.get("hand_action_scale") or 1.0)
        return TeleopAction(parts={"hand": self._commanded / scale}, driving=active)
