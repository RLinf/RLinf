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
import threading
import time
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
    except ModuleNotFoundError as error:
        if not (error.name or "").startswith("rlinf_dexhand"):
            raise
        raise ImportError(
            f"The glove pipeline requires {_DEXHAND_REQUIREMENT}; "
            f'run: pip install -U "{_DEXHAND_REQUIREMENT}"'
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

    def _build_retargeter(self, config: Mapping[str, Any]) -> Any:
        from rlinf_dexhand.pipeline import make_retargeter

        retargeter = make_retargeter(config)
        spec = retargeter.spec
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
        return retargeter

    def _build_driver(self, config: Mapping[str, Any]) -> Any:
        from rlinf_dexhand.glove.driver import PSIGloveDriver

        glove = config["glove"]
        return PSIGloveDriver(
            glove["type"], glove["side"], glove["port"], glove.get("baudrate", 115200)
        )

    def _open(self) -> Any:
        _require_dexhand_pipeline()
        config = self._load_pipeline_config()
        retargeter = self._build_retargeter(config)
        driver = self._build_driver(config)
        return _GloveReader(driver, retargeter, self._frequency)

    @property
    def observation_features(self) -> Features:
        """Return normalized retargeted finger positions."""
        return {"angles": {"shape": (6,), "dtype": "float32"}}

    def get_observation(self) -> Observation:
        """Read the latest validated retargeted sample without serial I/O."""
        return {"angles": self._device.read()}

    def on_reset(self, context: Mapping[str, Any] = MappingProxyType({})) -> None:
        """Synchronize with post-reset measured feedback when available."""
        start = context.get("hand_state")
        if start is None:
            start = context.get("hand_reset_pose", np.zeros(6))
        self._commanded = self._feedback(start)
        self._base = self._commanded.copy()
        self._baseline = None
        self._rebaseline = False

    @staticmethod
    def _feedback(value: Any) -> np.ndarray:
        measured = np.asarray(value, dtype=np.float64)
        if measured.shape != (6,) or not np.isfinite(measured).all():
            raise ValueError("Expected six finite measured hand positions")
        return measured.copy()

    def rebaseline(self) -> None:
        """Re-zero the next glove sample against the current hand command."""
        self._rebaseline = True

    def action(
        self, reading: Mapping[str, Any], context: Mapping[str, Any]
    ) -> TeleopAction:
        """Bound hand motion and synchronize each control takeover."""
        angles = self._feedback(reading["angles"])
        active = bool(context.get("hand_driving", False))
        if active:
            if (
                self._rebaseline
                or self._baseline is None
                or context.get("hand_rebaseline", False)
            ):
                if not self.APPLIES_WHILE_IDLE:
                    if "hand_state" not in context:
                        raise ValueError(
                            "Policy takeover requires measured 'hand_state' in context, "
                            f"got keys {sorted(context)}"
                        )
                    self._commanded = self._feedback(context["hand_state"])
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
        else:
            self._baseline = None
            if not self.APPLIES_WHILE_IDLE:
                return TeleopAction(parts={}, driving=False)
        return TeleopAction(parts={"hand": self._commanded.copy()}, driving=active)


class _GloveReader:
    """Own bounded serial reads off the step thread and surface reader failures."""

    def __init__(self, driver: Any, retargeter: Any, frequency: float) -> None:
        self.driver = driver
        self.retargeter = retargeter
        self._period = 1 / frequency
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._lock = threading.Lock()
        self._target: Optional[np.ndarray] = None
        self._received = 0.0
        self._error: Optional[Exception] = None
        self._thread = threading.Thread(
            target=self._run, daemon=True, name="glove-reader"
        )
        try:
            driver.start()
            self._thread.start()
            if not self._ready.wait(2.0):
                raise TimeoutError(
                    "Glove did not provide an initial sample within two seconds"
                )
            self.read()
        except BaseException:
            self.close()
            raise

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                started = time.monotonic()
                sample = self.driver.read()
                sample.require_valid()
                target = self.retargeter.update(sample)
                if target.spec != self.retargeter.spec:
                    raise ValueError(
                        "Retargeter changed hand specification during acquisition"
                    )
                values = target.spec.validate(target.values)
                with self._lock:
                    self._target = np.asarray(values, dtype=np.float32).copy()
                    self._received = time.monotonic()
                self._ready.set()
                self._stop.wait(max(0, self._period - (time.monotonic() - started)))
        except Exception as error:
            with self._lock:
                self._error = error
            self._ready.set()

    def read(self) -> np.ndarray:
        """Return a fresh target or raise the acquisition error."""
        with self._lock:
            if self._error is not None:
                raise RuntimeError(
                    "Glove acquisition or retargeting failed"
                ) from self._error
            if self._target is None or time.monotonic() - self._received > 0.5:
                raise RuntimeError("Glove target is missing or stale")
            return self._target.copy()

    def close(self) -> None:
        """Stop the bounded reader before closing its serial handle; safe to repeat."""
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self.driver.close()
