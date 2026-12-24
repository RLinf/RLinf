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

# Override of Ray's NPUAcceleratorManager
# https://github.com/ray-project/ray/blob/161849364a784442cc659fb9780f1a6adee85fce/python/ray/_private/accelerators/npu.py

import importlib.abc
import logging
import os
import sys
import threading
from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING, Optional

from .accelerator import AcceleratorManager, AcceleratorType, ProfileConfig

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import torch

    from ...connection import ConnectionOptions


@AcceleratorManager.register_profiling_config(AcceleratorType.NPU)
@dataclass
class AscendNPUProfileConfig(ProfileConfig):
    """Ascend NPU profiling configuration."""


def boolean_attention_mask(attn_mask, _cache={}, *, use_cache: bool = True):
    """The boolean form of a {0, -inf} float mask, or None if it carries biases.

    Verifying the mask forces a device sync, and HF models pass one mask tensor
    through every layer, so the verdict is cached per live tensor identity.
    """
    import weakref

    import torch

    if (
        attn_mask is None
        or not attn_mask.dtype.is_floating_point
        or attn_mask.requires_grad
    ):
        return None
    use_cache = use_cache and not torch.is_inference(attn_mask)
    version = attn_mask._version if use_cache else None
    entry = _cache.get(id(attn_mask)) if use_cache else None
    if entry is not None:
        ref, cached_version, result = entry
        if ref() is attn_mask and cached_version == version:
            return result
    floor = torch.finfo(attn_mask.dtype).min * 0.5
    keep = attn_mask == 0
    # An entirely masked finite row still has a softmax distribution. A
    # boolean row instead yields zero, so only all-minus-inf rows may convert.
    safe_rows = keep.any(dim=-1) | torch.isneginf(attn_mask).all(dim=-1)
    convertible = (keep | (attn_mask <= floor)).all() & safe_rows.all()
    result = keep if bool(convertible) else None
    if use_cache:
        if len(_cache) >= 8:
            _cache.clear()
        key = id(attn_mask)
        ref = weakref.ref(
            attn_mask,
            lambda dead_ref, k=key: (
                _cache.pop(k, None) if _cache.get(k, (None,))[0] is dead_ref else None
            ),
        )
        _cache[key] = (ref, version, result)
    return result


def prepare_packed_fa_kwargs(module: object, args: tuple, kwargs: dict) -> None:
    """Prepare host sequence lengths once for all native NPU FA2 layers."""
    positions = kwargs.get("position_ids")
    if (
        positions is None
        or positions.ndim != 2
        or positions.size(0) != 1
        or positions.numel() == 0
        or kwargs.get("use_cache")
        or kwargs.get("past_key_values") is not None
        or kwargs.get("attention_mask") is not None
        or "cu_seq_lens_q" in kwargs
    ):
        return

    positions = positions.cpu()
    if positions[0, 0] != 0:
        return

    from transformers.modeling_flash_attention_utils import (
        prepare_fa_kwargs_from_position_ids,
    )

    (cu_q, cu_k), (max_q, max_k) = prepare_fa_kwargs_from_position_ids(positions)
    kwargs.update(
        cu_seq_lens_q=cu_q,
        cu_seq_lens_k=cu_k,
        max_length_q=int(max_q),
        max_length_k=int(max_k),
    )


def install_npu_sdpa_mask_cast() -> bool:
    """Cast {0, -inf} float SDPA masks to boolean so the NPU keeps its fused kernel.

    torch-npu decomposes SDPA into matmul-softmax for floating masks (4-13x
    slower); the additive causal masks HF models build are boolean in content.
    Masks carrying real biases are left untouched. Idempotent; returns whether
    the wrapper is installed.
    """
    import torch

    functional = torch.nn.functional
    if getattr(functional.scaled_dot_product_attention, "_rlinf_npu_mask_cast", False):
        return True
    if not (hasattr(torch, "npu") and torch.npu.is_available()):
        return False

    original = functional.scaled_dot_product_attention

    def scaled_dot_product_attention(
        query, key, value, attn_mask=None, *args, **kwargs
    ):
        if attn_mask is not None and attn_mask.dtype.is_floating_point:
            capturing = getattr(torch.npu, "is_current_stream_capturing", None)
            # Evaluating boolean_attention_mask reads a device scalar on the
            # host, which is illegal during stream capture and cannot re-check
            # mask values copied into static buffers on replay.
            if capturing is None or not capturing():
                keep = boolean_attention_mask(attn_mask, use_cache=True)
                if keep is not None:
                    attn_mask = keep
        return original(query, key, value, attn_mask, *args, **kwargs)

    scaled_dot_product_attention._rlinf_npu_mask_cast = True
    functional.scaled_dot_product_attention = scaled_dot_product_attention
    logger.info("NPU SDPA float-mask cast installed (FlashAttentionScore path).")
    return True


_LLAMA_ROTARY_MODULE_NAME = "transformers.models.llama.modeling_llama"


def _patch_llama_rotary_module(modeling_llama, torch_npu) -> bool:
    """Replace ``modeling_llama.apply_rotary_pos_emb`` with the fused NPU op."""
    original = getattr(modeling_llama, "apply_rotary_pos_emb", None)
    if original is None:
        logger.warning(
            "Skipping NPU fused rotary patch: %s has no apply_rotary_pos_emb.",
            getattr(modeling_llama, "__name__", _LLAMA_ROTARY_MODULE_NAME),
        )
        return False
    if getattr(original, "_rlinf_npu_fused", False):
        return True

    def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
        cos = cos.unsqueeze(unsqueeze_dim)
        sin = sin.unsqueeze(unsqueeze_dim)
        return (
            torch_npu.npu_rotary_mul(q, cos, sin),
            torch_npu.npu_rotary_mul(k, cos, sin),
        )

    apply_rotary_pos_emb._rlinf_npu_fused = True
    modeling_llama.apply_rotary_pos_emb = apply_rotary_pos_emb
    logger.info("NPU fused rotary embedding installed for Llama models.")
    return True


class _LlamaRotaryPatchLoader(importlib.abc.Loader):
    """Loader wrapper that applies the NPU fused rotary patch right after exec."""

    def __init__(self, wrapped_loader, torch_npu):
        self._wrapped_loader = wrapped_loader
        self._torch_npu = torch_npu

    def __getattr__(self, name):
        return getattr(self._wrapped_loader, name)

    def create_module(self, spec):
        create = getattr(self._wrapped_loader, "create_module", None)
        if create is not None:
            return create(spec)
        return None

    def exec_module(self, module):
        try:
            self._wrapped_loader.exec_module(module)
            _patch_llama_rotary_module(module, self._torch_npu)
        finally:
            module.__loader__ = self._wrapped_loader
            spec = getattr(module, "__spec__", None)
            if spec is not None:
                spec.loader = self._wrapped_loader


class _LlamaRotaryPatchFinder(importlib.abc.MetaPathFinder):
    """Deferred import hook that patches HF Llama rotary only when imported.

    Installing this hook during worker startup avoids cold-importing the entire
    ``transformers`` package on every Ray worker (e.g. scheduler, comm, or env
    workers that never instantiate a Llama-family model). Kept on ``sys.meta_path``
    so ``importlib.reload`` re-applies the patch as well.
    """

    def __init__(self, torch_npu):
        self._torch_npu = torch_npu
        self._local = threading.local()

    def find_spec(self, fullname, path, target=None):
        if fullname != _LLAMA_ROTARY_MODULE_NAME or getattr(
            self._local, "in_progress", False
        ):
            return None
        self._local.in_progress = True
        try:
            meta_path = list(sys.meta_path)
            try:
                start = meta_path.index(self) + 1
            except ValueError:
                start = 0
            for finder in meta_path[start:]:
                find_spec = getattr(finder, "find_spec", None)
                if find_spec is None:
                    continue
                spec = find_spec(fullname, path, target)
                if (
                    spec is not None
                    and spec.loader is not None
                    and hasattr(spec.loader, "exec_module")
                ):
                    spec.loader = _LlamaRotaryPatchLoader(spec.loader, self._torch_npu)
                    return spec
            return None
        finally:
            self._local.in_progress = False


def install_npu_fused_rotary() -> bool:
    """Serve HF Llama's rotary embedding from ``npu_rotary_mul`` (3x faster).

    Module-level, so every Llama-family model built afterwards picks it up.
    Idempotent; returns whether the patch is installed.
    """
    import torch

    if not (hasattr(torch, "npu") and torch.npu.is_available()):
        return False
    try:
        import torch_npu
        from transformers.models.llama import modeling_llama
    except ImportError:
        return False
    return _patch_llama_rotary_module(modeling_llama, torch_npu)


def install_npu_fused_rotary_lazy() -> bool:
    """Install the NPU fused rotary patch immediately if loaded, or lazily on import.

    Avoids eagerly importing ``transformers`` on workers that never use HF Llama
    models while guaranteeing that any subsequent import of
    ``transformers.models.llama.modeling_llama`` receives the fused rotary patch.
    """
    import torch

    if not (hasattr(torch, "npu") and torch.npu.is_available()):
        return False
    try:
        import torch_npu
    except ImportError:
        return False

    existing = sys.modules.get(_LLAMA_ROTARY_MODULE_NAME)
    if existing is not None:
        return _patch_llama_rotary_module(existing, torch_npu)

    if any(isinstance(finder, _LlamaRotaryPatchFinder) for finder in sys.meta_path):
        return True

    sys.meta_path.insert(0, _LlamaRotaryPatchFinder(torch_npu))
    return True


@cache
def _probe_npu_tensor_ipc() -> bool:
    """Return whether the active torch_npu + CANN runtime exports native NPU IPC handles."""
    try:
        import torch
        import torch.multiprocessing.reductions as mp_reductions
        import torch_npu  # noqa: F401
    except ImportError:
        return False
    if not hasattr(torch.UntypedStorage, "_share_npu_"):
        return False
    if not torch.npu.is_available():
        return False
    try:
        probe = torch.empty((1,), dtype=torch.uint8, device="npu")
        rebuild_fn, _ = mp_reductions.reduce_tensor(probe)
        # Native NPU IPC returns a handle rebuilder (e.g. rebuild_npu_tensor);
        # torch._utils.* rebuilders fall back to pickling the full tensor bytes.
        return getattr(rebuild_fn, "__module__", "") != "torch._utils"
    except Exception:
        return False


@AcceleratorManager.register_manager(AcceleratorType.NPU)
class AscendNPUManager(AcceleratorManager):
    """Utility Class for Ascend NPU."""

    @staticmethod
    def get_num_devices():
        """Get the number of Ascend NPU devices on the node."""
        try:
            from ray._private.accelerators.npu import NPUAcceleratorManager

            return NPUAcceleratorManager.get_current_node_num_accelerators()
        except ImportError:
            try:
                import torch
                import torch_npu  # noqa: F401
            except ImportError:
                return 0
            if hasattr(torch, "npu") and torch.npu.is_available():
                return torch.npu.device_count()
            return 0

    @staticmethod
    def get_accelerator_type():
        """Get the type of the accelerator."""
        return AcceleratorType.NPU

    @staticmethod
    def get_accelerator_model():
        """Get the model of the Ascend NPU."""
        try:
            from ray._private.accelerators.npu import NPUAcceleratorManager

            return NPUAcceleratorManager.get_current_node_accelerator_type()
        except ImportError:
            try:
                import torch
                import torch_npu  # noqa: F401
            except ImportError:
                return None
            if hasattr(torch, "npu") and torch.npu.is_available():
                return torch.npu.get_device_name(0)
            return None

    @staticmethod
    def get_accelerator_env_var(visible_accelerators: list[str]) -> dict[str, str]:
        """Get the environment variables related to the accelerator.

        Args:
            visible_accelerators (List[str]): A list of visible accelerator IDs.

        Returns:
            Dict[str, str]: A dictionary containing the accelerator environment variables.
        """
        env_vars = {}
        visible_accelerators_str = ",".join(visible_accelerators)

        env_vars["ASCEND_RT_VISIBLE_DEVICES"] = visible_accelerators_str
        env_vars["RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES"] = "1"
        # https://github.com/ray-project/ray/blob/161849364a784442cc659fb9780f1a6adee85fce/python/ray/_private/accelerators/npu.py#L91

        return env_vars

    @staticmethod
    def get_visible_devices():
        """Get the visible device IDs."""
        visible_devices = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", None)

        if visible_devices is None or visible_devices == "":
            return []
        else:
            try:
                visible_devices = [int(v.strip()) for v in visible_devices.split(",")]
            except ValueError:
                raise ValueError(
                    f"Invalid visible device IDs: {visible_devices}. "
                    "Please ensure they are integers separated by commas."
                )
            return visible_devices

    @staticmethod
    def get_ccl_backend():
        """Get the CCL backend."""
        return "hccl"

    @staticmethod
    def supports_tensor_ipc() -> bool:
        """Return whether native NPU tensor IPC handles are supported."""
        return _probe_npu_tensor_ipc()

    @staticmethod
    def get_ccl_socket_ifname_env_var() -> str:
        """Get the network socket interface name environment variable.

        Returns:
            str: The network socket interface name environment variable.
        """
        return "HCCL_SOCKET_IFNAME"

    @staticmethod
    def get_torch_platform():
        """Get the PyTorch platform module."""
        import torch
        import torch_npu  # noqa: F401

        # torch.cuda.ipc_collect() exists for inter-process CUDA tensor cleanup;
        # torch_npu doesn't expose it (NPU has no equivalent IPC mechanism).
        # Scheduler call sites (AccelPlane, utils.utils) invoke
        # `Worker.torch_platform.ipc_collect()` unconditionally, so attach a
        # no-op when missing instead of guarding every call site.
        if not hasattr(torch.npu, "ipc_collect"):
            torch.npu.ipc_collect = lambda: None
        return torch.npu

    @staticmethod
    def get_device_type() -> str:
        """Get the device type."""
        return "npu"

    @staticmethod
    def setup_worker_torch() -> None:
        """Install the fused-kernel SDPA and lazy rotary-embedding routes."""
        install_npu_sdpa_mask_cast()
        install_npu_fused_rotary_lazy()

    @staticmethod
    def supports_native_attention(implementation: str) -> bool:
        """Transformers provides FA2 through torch_npu without the flash-attn package."""
        return implementation == "flash_attention_2"

    @classmethod
    def prepare_hf_model(cls, model: "torch.nn.Module", implementation: str) -> None:
        """Share packed sequence lengths across native FA2 layers."""
        if cls.supports_native_attention(implementation):
            # FSDP prepends its input transfer hook, so the lengths stay on the host.
            model.register_forward_pre_hook(prepare_packed_fa_kwargs, with_kwargs=True)

    @staticmethod
    def get_accel_pg_options(options: Optional["ConnectionOptions"]):
        """Get the accelerator CCL process group options."""
        return None
