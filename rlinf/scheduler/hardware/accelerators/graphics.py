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

"""Lightweight hardware-graphics probes for accelerator devices."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path


def has_nvidia_hardware_graphics(
    *,
    dev_root: Path = Path("/dev"),
    environ: Mapping[str, str] | None = None,
) -> bool:
    """Return whether readable NVIDIA devices with graphics support are present.

    In NVIDIA Container Toolkit environments, ``NVIDIA_DRIVER_CAPABILITIES``
    controls whether graphics libraries (EGL, OpenGL, Vulkan) are mounted into
    the container. When set, hardware graphics require ``"graphics"`` or
    ``"all"``; when unset (such as on bare-metal Linux hosts), readable
    ``/dev/nvidiactl`` and ``/dev/nvidia<N>`` nodes indicate hardware graphics.

    Args:
        dev_root: Directory containing device nodes (defaults to ``/dev``).
        environ: Environment mapping to inspect (defaults to ``os.environ``).

    Returns:
        ``True`` if graphics-capable NVIDIA device nodes are accessible.
    """
    env = os.environ if environ is None else environ
    raw_caps = env.get("NVIDIA_DRIVER_CAPABILITIES")
    if raw_caps is not None:
        caps = {tok.strip().lower() for tok in raw_caps.split(",") if tok.strip()}
        if not (caps & {"graphics", "all"}):
            return False

    nvidiactl = dev_root / "nvidiactl"
    if not (nvidiactl.exists() and os.access(nvidiactl, os.R_OK | os.W_OK)):
        return False
    for dev in dev_root.glob("nvidia[0-9]*"):
        if dev.name[6:].isdigit() and os.access(dev, os.R_OK | os.W_OK):
            return True
    return False


__all__ = ["has_nvidia_hardware_graphics"]
