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

import ctypes
import importlib.abc
import logging
import os
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING, Any, Optional

import torch

from .accelerator import (
    AcceleratorManager,
    AcceleratorType,
    DeviceIpcRuntime,
    ProfileConfig,
)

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


def _prepare_packed_fa_kwargs(module: object, args: tuple, kwargs: dict) -> None:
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


class AscendIpcRuntime(DeviceIpcRuntime):
    """CANN ``aclrtIpcMem*`` raw HBM IPC slab runtime bound via ``libacl_rt.so`` / ``libascendcl.so``.

    Allocates standalone ``aclrtMalloc`` device slabs (bypassing PyTorch's
    caching-allocator sub-block offsets) and copies tensor payloads directly
    between same-device processes with ``aclrtMemcpyAsync``.
    """

    ACL_SUCCESS: int = 0
    ACL_MEM_MALLOC_HUGE_FIRST: int = 0
    ACL_MEMCPY_DEVICE_TO_DEVICE: int = 3
    ACL_RT_IPC_MEM_EXPORT_FLAG_DEFAULT: int = 0
    ACL_RT_IPC_MEM_EXPORT_FLAG_DISABLE_PID_VALIDATION: int = 1
    ACL_RT_IPC_MEM_IMPORT_FLAG_DEFAULT: int = 0
    ACL_RT_IPC_MEM_IMPORT_FLAG_ENABLE_PEER_ACCESS: int = 1
    ACL_IPC_KEY_LEN: int = 65
    # 2 MiB satisfies 4 KB, 64 KB (aarch64), and 2 MiB huge-page alignment checks
    # enforced by halShmemCreateHandle across Ascend 910B, 910C, and 950 drivers.
    ACL_IPC_ALIGN_BYTES: int = 2 * 1024 * 1024

    _REQUIRED_IPC_SYMBOLS: tuple[str, ...] = (
        "aclrtMalloc",
        "aclrtFree",
        "aclrtMemcpyAsync",
        "aclrtSynchronizeStream",
        "aclrtIpcMemGetExportKey",
        "aclrtIpcMemImportByKey",
        "aclrtIpcMemClose",
    )

    _probe_lock = threading.Lock()
    _probed: bool = False
    _cached_runtime: Optional["AscendIpcRuntime"] = None

    def __init__(
        self,
        lib: Any,
        *,
        stream_provider: Optional[Callable[[torch.device], int]] = None,
        device_setter: Optional[Callable[[torch.device], None]] = None,
    ) -> None:
        """Bind required CANN runtime IPC symbols from ``lib``."""
        self._lib = lib
        self._stream_provider = stream_provider
        self._device_setter = device_setter
        self._preferred_import_flag: int = self.ACL_RT_IPC_MEM_IMPORT_FLAG_DEFAULT

        self._aclrtMalloc = self._bind(
            lib,
            "aclrtMalloc",
            [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_int],
            ctypes.c_int,
        )
        self._aclrtFree = self._bind(lib, "aclrtFree", [ctypes.c_void_p], ctypes.c_int)
        self._aclrtMemcpyAsync = self._bind(
            lib,
            "aclrtMemcpyAsync",
            [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_int,
                ctypes.c_void_p,
            ],
            ctypes.c_int,
        )
        self._aclrtSynchronizeStream = self._bind(
            lib, "aclrtSynchronizeStream", [ctypes.c_void_p], ctypes.c_int
        )
        self._aclrtIpcMemGetExportKey = self._bind(
            lib,
            "aclrtIpcMemGetExportKey",
            [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_char_p,
                ctypes.c_size_t,
                ctypes.c_uint64,
            ],
            ctypes.c_int,
        )
        self._aclrtIpcMemImportByKey = self._bind(
            lib,
            "aclrtIpcMemImportByKey",
            [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_uint64],
            ctypes.c_int,
        )
        self._aclrtIpcMemClose = self._bind(
            lib, "aclrtIpcMemClose", [ctypes.c_char_p], ctypes.c_int
        )
        self._aclrtIpcMemSetImportPid = self._bind_optional(
            lib,
            "aclrtIpcMemSetImportPid",
            [ctypes.c_char_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_size_t],
            ctypes.c_int,
        )
        self._aclrtDeviceGetBareTgid = self._bind_optional(
            lib,
            "aclrtDeviceGetBareTgid",
            [ctypes.POINTER(ctypes.c_int32)],
            ctypes.c_int,
        )

    @staticmethod
    def _bind(lib: Any, name: str, argtypes: list[Any], restype: Any) -> Any:
        fn = getattr(lib, name)
        if isinstance(lib, ctypes.CDLL):
            fn.argtypes = argtypes
            fn.restype = restype
        return fn

    @staticmethod
    def _bind_optional(
        lib: Any, name: str, argtypes: list[Any], restype: Any
    ) -> Any | None:
        fn = getattr(lib, name, None)
        if fn is None:
            return None
        if isinstance(lib, ctypes.CDLL):
            fn.argtypes = argtypes
            fn.restype = restype
        return fn

    @classmethod
    def _has_required_symbols(cls, lib: Any) -> bool:
        try:
            for name in cls._REQUIRED_IPC_SYMBOLS:
                getattr(lib, name)
            return True
        except AttributeError:
            return False

    @classmethod
    def _load_ascendcl(cls) -> ctypes.CDLL | None:
        # CANN 8.5/9.x (including Ascend 950) splits runtime symbols into
        # libacl_rt.so under /usr/local/Ascend/cann/lib64/, while CANN 8.x
        # ships monolithic libascendcl.so under ascend-toolkit/latest/lib64/.
        lib_names = ("libacl_rt.so", "libascendcl.so")
        search_dirs: list[str | None] = [None]
        for env_key in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME"):
            base = os.environ.get(env_key)
            if base:
                search_dirs.append(os.path.join(base, "lib64"))
        search_dirs.extend(
            (
                "/usr/local/Ascend/cann/lib64",
                "/usr/local/Ascend/ascend-toolkit/latest/lib64",
            )
        )
        seen: set[str] = set()
        for directory in search_dirs:
            for lib_name in lib_names:
                path = (
                    lib_name if directory is None else os.path.join(directory, lib_name)
                )
                if path in seen:
                    continue
                seen.add(path)
                try:
                    lib = ctypes.CDLL(path)
                except OSError:
                    continue
                if cls._has_required_symbols(lib):
                    return lib
        return None

    @classmethod
    def _align_ipc_size(cls, size_bytes: int) -> int:
        align = cls.ACL_IPC_ALIGN_BYTES
        return ((size_bytes + align - 1) // align) * align

    @classmethod
    def get(cls) -> Optional["AscendIpcRuntime"]:
        """Return the process-wide ``AscendIpcRuntime`` after a live 2 MiB probe, or ``None``."""
        if cls._probed:
            return cls._cached_runtime
        with cls._probe_lock:
            if cls._probed:
                return cls._cached_runtime
            runtime = cls._probe_runtime()
            cls._cached_runtime = runtime
            cls._probed = True
            return runtime

    @classmethod
    def _probe_runtime(cls) -> Optional["AscendIpcRuntime"]:
        try:
            import torch_npu  # noqa: F401
        except ImportError:
            return None
        if not hasattr(torch, "npu") or not torch.npu.is_available():
            return None
        lib = cls._load_ascendcl()
        if lib is None:
            return None
        try:
            runtime = cls(lib)
            dev = torch.device(f"npu:{torch.npu.current_device()}")
            ptr, key = runtime.alloc_exported_slab(cls.ACL_IPC_ALIGN_BYTES, dev)
            runtime.free_exported_slab(ptr, key, dev)
            return runtime
        except Exception as exc:
            logger.debug("Ascend CANN device IPC probe unavailable: %s", exc)
            return None

    def _set_device(self, device: torch.device) -> None:
        if self._device_setter is not None:
            self._device_setter(device)
            return
        if device.type == "npu":
            torch.npu.set_device(device)

    def _current_stream_ptr(self, device: torch.device) -> int:
        if self._stream_provider is not None:
            return int(self._stream_provider(device))
        return int(torch.npu.current_stream(device).npu_stream)

    def get_peer_pid(self) -> Optional[int]:
        """Return the host-namespace TGID via ``aclrtDeviceGetBareTgid`` or ``os.getpid()``."""
        if self._aclrtDeviceGetBareTgid is not None:
            tgid = ctypes.c_int32(0)
            rc = int(self._aclrtDeviceGetBareTgid(ctypes.byref(tgid)))
            if rc == self.ACL_SUCCESS and tgid.value > 0:
                return int(tgid.value)
        return os.getpid()

    def _malloc(self, size_bytes: int) -> tuple[ctypes.c_void_p, int]:
        dev_ptr = ctypes.c_void_p()
        rc = int(
            self._aclrtMalloc(
                ctypes.byref(dev_ptr),
                size_bytes,
                self.ACL_MEM_MALLOC_HUGE_FIRST,
            )
        )
        addr = dev_ptr.value
        if rc != self.ACL_SUCCESS or not addr:
            raise RuntimeError(
                f"aclrtMalloc({size_bytes} bytes) failed with error code {rc}."
            )
        return dev_ptr, int(addr)

    def alloc_exported_slab(
        self,
        size_bytes: int,
        device: torch.device,
        peer_pid: Optional[int] = None,
    ) -> tuple[int, bytes]:
        """Allocate a 2 MiB-aligned slab via ``aclrtMalloc`` and export its CANN IPC key."""
        if size_bytes <= 0:
            raise ValueError(f"Expected positive slab size_bytes, got {size_bytes}.")
        alloc_bytes = self._align_ipc_size(size_bytes)
        self._set_device(device)
        dev_ptr, dev_addr = self._malloc(alloc_bytes)
        errors: list[str] = []

        # Prefer DEFAULT export (+ SetImportPid when peer TGID is known) because
        # older Ascend drivers reject DISABLE_PID_VALIDATION and taint dev_ptr
        # after a rejected export call; re-allocate a fresh buffer before fallback.
        if peer_pid is not None and self._aclrtIpcMemSetImportPid is not None:
            key_buf = ctypes.create_string_buffer(self.ACL_IPC_KEY_LEN)
            rc = int(
                self._aclrtIpcMemGetExportKey(
                    dev_ptr,
                    alloc_bytes,
                    key_buf,
                    self.ACL_IPC_KEY_LEN,
                    self.ACL_RT_IPC_MEM_EXPORT_FLAG_DEFAULT,
                )
            )
            if rc == self.ACL_SUCCESS and key_buf.value:
                pid_arr = (ctypes.c_int32 * 1)(int(peer_pid))
                rc_pid = int(self._aclrtIpcMemSetImportPid(key_buf, pid_arr, 1))
                if rc_pid == self.ACL_SUCCESS:
                    return dev_addr, bytes(key_buf.value)
                errors.append(f"flag=0/set_pid: rc={rc_pid}")
                self._aclrtIpcMemClose(key_buf)
            else:
                errors.append(f"flag=0: rc={rc}")
            self._aclrtFree(dev_ptr)
            dev_ptr, dev_addr = self._malloc(alloc_bytes)
            flag_order = (self.ACL_RT_IPC_MEM_EXPORT_FLAG_DISABLE_PID_VALIDATION,)
        else:
            flag_order = (
                self.ACL_RT_IPC_MEM_EXPORT_FLAG_DEFAULT,
                self.ACL_RT_IPC_MEM_EXPORT_FLAG_DISABLE_PID_VALIDATION,
            )

        for attempt, flag in enumerate(flag_order):
            if attempt > 0:
                self._aclrtFree(dev_ptr)
                dev_ptr, dev_addr = self._malloc(alloc_bytes)
            key_buf = ctypes.create_string_buffer(self.ACL_IPC_KEY_LEN)
            rc = int(
                self._aclrtIpcMemGetExportKey(
                    dev_ptr,
                    alloc_bytes,
                    key_buf,
                    self.ACL_IPC_KEY_LEN,
                    flag,
                )
            )
            if rc == self.ACL_SUCCESS and key_buf.value:
                return dev_addr, bytes(key_buf.value)
            errors.append(f"flag={flag}: rc={rc}")

        self._aclrtFree(dev_ptr)
        raise RuntimeError(
            f"aclrtIpcMemGetExportKey({alloc_bytes} bytes) failed ({', '.join(errors)})."
        )

    def import_slab(self, key: bytes, device: torch.device) -> int:
        """Map an exported CANN IPC key onto ``device`` and return its remote pointer."""
        if not key:
            raise ValueError("Expected non-empty CANN IPC key.")
        self._set_device(device)
        # Try the preferred flag first (DEFAULT=0 initially, required on older
        # drivers that reject ENABLE_PEER_ACCESS=1 with 207000) and fall back
        # to the alternate flag if rejected; failed opens do not taint key.
        primary = self._preferred_import_flag
        alternate = (
            self.ACL_RT_IPC_MEM_IMPORT_FLAG_ENABLE_PEER_ACCESS
            if primary == self.ACL_RT_IPC_MEM_IMPORT_FLAG_DEFAULT
            else self.ACL_RT_IPC_MEM_IMPORT_FLAG_DEFAULT
        )
        errors: list[str] = []
        for flag in (primary, alternate):
            dev_ptr = ctypes.c_void_p()
            rc = int(
                self._aclrtIpcMemImportByKey(
                    ctypes.byref(dev_ptr),
                    key,
                    flag,
                )
            )
            if rc == self.ACL_SUCCESS and dev_ptr.value:
                self._preferred_import_flag = flag
                return int(dev_ptr.value)
            errors.append(f"flag={flag}: rc={rc}")
        raise RuntimeError(f"aclrtIpcMemImportByKey failed ({', '.join(errors)}).")

    def close_imported_slab(self, key: bytes, device: torch.device) -> None:
        """Close an imported CANN IPC key on ``device`` (before exporter frees it)."""
        if not key:
            return
        self._set_device(device)
        rc = int(self._aclrtIpcMemClose(key))
        if rc != self.ACL_SUCCESS:
            logger.warning("aclrtIpcMemClose(imported) returned error code %d.", rc)

    def free_exported_slab(
        self, dev_ptr: int, key: bytes, device: torch.device
    ) -> None:
        """Close an exported CANN IPC key and release its ``aclrtMalloc`` buffer."""
        self._set_device(device)
        if key:
            rc = int(self._aclrtIpcMemClose(key))
            if rc != self.ACL_SUCCESS:
                logger.warning("aclrtIpcMemClose(exported) returned error code %d.", rc)
        if dev_ptr:
            rc_free = int(self._aclrtFree(ctypes.c_void_p(dev_ptr)))
            if rc_free != self.ACL_SUCCESS:
                logger.warning("aclrtFree returned error code %d.", rc_free)

    def copy_d2d_async(
        self,
        dst_ptr: int,
        src_ptr: int,
        nbytes: int,
        device: torch.device,
    ) -> None:
        """Copy ``nbytes`` asynchronously between device pointers on ``device``'s current stream."""
        if nbytes <= 0:
            return
        self._set_device(device)
        stream_ptr = self._current_stream_ptr(device)
        rc = int(
            self._aclrtMemcpyAsync(
                ctypes.c_void_p(dst_ptr),
                nbytes,
                ctypes.c_void_p(src_ptr),
                nbytes,
                self.ACL_MEMCPY_DEVICE_TO_DEVICE,
                ctypes.c_void_p(stream_ptr),
            )
        )
        if rc != self.ACL_SUCCESS:
            raise RuntimeError(
                f"aclrtMemcpyAsync(D2D, {nbytes} bytes) failed with error code {rc}."
            )

    def sync_stream(self, device: torch.device) -> None:
        """Synchronize the current NPU stream on ``device``."""
        self._set_device(device)
        stream_ptr = self._current_stream_ptr(device)
        rc = int(self._aclrtSynchronizeStream(ctypes.c_void_p(stream_ptr)))
        if rc != self.ACL_SUCCESS:
            raise RuntimeError(f"aclrtSynchronizeStream failed with error code {rc}.")


@AcceleratorManager.register_manager(AcceleratorType.NPU)
class AscendNPUManager(AcceleratorManager):
    """Utility Class for Ascend NPU."""

    # HCCL cannot all-reduce double-precision tensors.
    statistics_dtype = torch.float32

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
    def get_device_ipc_runtime() -> Optional[DeviceIpcRuntime]:
        """Return the CANN ``aclrtIpcMem*`` slab IPC runtime when available."""
        return AscendIpcRuntime.get()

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
            model.register_forward_pre_hook(_prepare_packed_fa_kwargs, with_kwargs=True)

    @staticmethod
    def get_accel_pg_options(options: Optional["ConnectionOptions"]):
        """Get the accelerator CCL process group options."""
        return None
