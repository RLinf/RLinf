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

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from rlinf.envs.host import HostCapabilities


def configure_software_render(
    env_args: dict[str, Any],
    *,
    save_video: bool,
    seed_offset: int = 0,
    total_num_processes: int = 1,
    worker_info: Any = None,
    host: HostCapabilities | None = None,
) -> dict[str, str]:
    """Configure software Vulkan rendering when hardware graphics are absent.

    Applies Mesa lavapipe ICD, shader cache, and adaptive ``LP_NUM_THREADS``
    before ``gym.make`` initializes SAPIEN, and drops unused human-render
    cameras when ``save_video`` is disabled under software rendering.
    """
    from dataclasses import replace

    from rlinf.envs.host import HostCapabilities
    from rlinf.envs.process import ProcessConfig

    caps = host if host is not None else HostCapabilities.probe()
    render_backend = str(env_args.get("render_backend") or "").lower()
    explicit_sw_backend = render_backend in ("cpu", "sapien_cpu")
    effective_caps = (
        replace(caps, has_hardware_graphics=False)
        if explicit_sw_backend and caps.has_hardware_graphics
        else caps
    )
    _, total_local_workers = ProcessConfig.local_worker_layout(
        1,
        seed_offset=seed_offset,
        total_num_processes=total_num_processes,
        worker_info=worker_info,
    )
    soft_env = ProcessConfig.apply_software_render_env(
        "vulkan",
        total_local_workers=total_local_workers,
        host=effective_caps,
    )

    is_software = (
        ProcessConfig.is_software_render_active("vulkan", host=effective_caps)
        or explicit_sw_backend
        or bool(soft_env)
    )
    if (
        is_software
        and caps.software_vulkan_icd is not None
        and not render_backend.startswith("pci:")
        and render_backend != "none"
    ):
        # SAPIEN exposes Mesa lavapipe (llvmpipe) at pci:0000:00:00.0 and
        # rejects "cpu", "sapien_cpu", and "gpu" when CUDA Vulkan is absent.
        env_args["render_backend"] = "pci:0000:00:00.0"
    import torch

    sim_backend = str(env_args.get("sim_backend") or "auto").lower()
    if (
        torch.version.cuda is None or not torch.cuda.is_available()
    ) and sim_backend not in ("cpu", "physx_cpu"):
        # SAPIEN GPU PhysX requires NVIDIA CUDA; ROCm reports
        # torch.cuda.is_available()=True via HIP (including hardware-graphics
        # Radeon GPUs), causing ManiSkill's "auto"/"gpu" backend to fail
        # finding sapien.Device("cuda").
        env_args["sim_backend"] = "physx_cpu"
    if is_software and not save_video:
        env_args["render_mode"] = None
    return soft_env


def allow_pci_render_backend() -> None:
    """Let ManiSkill accept a full ``pci:<domain>:<bus>:<slot>.<func>`` render backend.

    ManiSkill documents ``pci:...`` as the way to pick a renderer on machines
    without CUDA, but ``parse_backend_device_id`` splits the string on every
    colon and unpacks exactly two values, so a real PCI address raises
    ``ValueError`` before SAPIEN sees it. Keep such a backend intact and let
    SAPIEN resolve it; everything else keeps ManiSkill's own parsing.

    Idempotent, and a no-op for a ManiSkill that is absent or parses backend
    strings some other way.
    """
    try:
        from mani_skill.envs.utils.system import backend
    except ImportError:
        return

    original_parse = getattr(backend, "parse_backend_device_id", None)
    if original_parse is None or getattr(original_parse, "_rlinf_pci_patched", False):
        return

    def parse_backend_device_id(device_backend):
        if isinstance(device_backend, str) and device_backend.startswith("pci:"):
            return device_backend, None
        return original_parse(device_backend)

    parse_backend_device_id._rlinf_pci_patched = True
    backend.parse_backend_device_id = parse_backend_device_id


def get_batch_rng_state(batched_rng):
    state = {
        "rngs": batched_rng.rngs,
    }
    return state


def set_batch_rng_state(state: dict):
    from mani_skill.envs.utils.randomization.batched_rng import BatchedRNG

    return BatchedRNG.from_rngs(state["rngs"])
