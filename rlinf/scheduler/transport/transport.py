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

"""Dual-plane transport coordinating a CPU data plane and a lazy accelerator plane."""

from __future__ import annotations

import contextlib
import itertools
import logging
import os
import socket
import struct
import threading
from collections.abc import Callable, Iterator, Sequence
from datetime import timedelta
from typing import TYPE_CHECKING, Any, ClassVar

import torch
import torch.distributed as dist

from ..hardware import AcceleratorType, AcceleratorUtil
from ..trace import emit_scheduler_trace
from .accel_plane import AccelPlane
from .codec import BinaryFrameCodec
from .cpu_plane import (
    CPUTensorChannel,
    CPUTensorGroup,
    SocketDistWork,
    SocketStreamIO,
    _AbortFlag,
    _DecoderError,
)
from .errors import TransportError
from .slab import DeviceIpcSlabSession, SlabCodec

if TYPE_CHECKING:
    from torch._C._distributed_c10d import Store, Work

    from ..connection.spec import ConnectionOptions, ConnectionSpec, PeerSpec

_warned_ccl_reasons: set[tuple[AcceleratorType, str]] = set()
_warned_ccl_reasons_lock = threading.Lock()


class Transport:
    """Multi-channel transport owning CPU and accelerator data planes."""

    CPU: str = "cpu"
    DEVICE_IPC_SLAB_BYTES: ClassVar[int] = 32 * 1024 * 1024
    _POOL_SLAB_BYTES: ClassVar[int] = 32 * 1024 * 1024
    _MIN_SLAB_BYTES: ClassVar[int] = 16 * 1024 * 1024
    _MAX_SLAB_BYTES: ClassVar[int] = 512 * 1024 * 1024
    _IPC_TAG_SHM: ClassVar[int] = 0
    _IPC_TAG_DEV_IPC: ClassVar[int] = 1
    _IPC_TAG_DEV_IPC_INIT: ClassVar[int] = 2
    _IPC_HDR_STRUCT: ClassVar[struct.Struct] = struct.Struct("<BB")
    _IPC_INIT_STRUCT: ClassVar[struct.Struct] = struct.Struct("<BBI")
    _instance_counter = itertools.count(1)

    def __init__(
        self,
        *,
        rank: int,
        num_channels: int,
        spec: ConnectionSpec,
        codec: BinaryFrameCodec | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        """Bind a transport instance to a :class:`ConnectionSpec` without connecting yet.

        Args:
            rank: Local rank in ``0 .. spec.world_size - 1``.
            num_channels: Number of concurrent directional/collective channels.
            spec: Immutable connection specification describing all peers.
            codec: Optional shared :class:`BinaryFrameCodec` for metadata framing.
            logger: Optional diagnostic logger.
        """
        self._rank = rank
        self._peer_rank = 1 if rank == 0 else 0
        self._world_size = spec.world_size
        self._num_channels = num_channels
        self._spec = spec
        self._group_name = spec.name
        self._codec = codec or BinaryFrameCodec()
        self._meta_codec = BinaryFrameCodec(compression="none", strict_types=True)
        self._logger = logger or logging.getLogger(__name__)
        self._is_initialized = False
        self._init_in_progress = False

        accel_type = (
            spec.peers[0].accelerator_type if spec.peers else AcceleratorType.NO_ACCEL
        )
        accel_model = spec.peers[0].accelerator_model if spec.peers else None
        same_pid_pair = (
            spec.world_size == 2
            and spec.peers[0].pid is not None
            and spec.peers[0].pid == spec.peers[1].pid
            and spec.peers[0].host_id is not None
            and spec.peers[0].host_id == spec.peers[1].host_id
        )
        reason: str | None = None
        if self._ccl_disabled_by_config(accel_type):
            reason = "disabled_by_config"
        elif same_pid_pair:
            reason = "same_process"
        elif any(
            peer.accelerator_type != accel_type or peer.accelerator_model != accel_model
            for peer in spec.peers
        ):
            reason = "heterogeneous_model"
        elif accel_type == AcceleratorType.NO_ACCEL:
            reason = "cpu_only"
        elif accel_type not in AcceleratorUtil.CCL_SUPPORT_LIST:
            reason = "unsupported_type"
        elif not AcceleratorUtil.supports_tensor_ipc(
            accel_type
        ) and self._group_shares_accelerator(spec.peers):
            reason = "shared_device"
        elif not AcceleratorUtil.supports_native_ccl(accel_type):
            reason = "build_unavailable"

        self._no_accel_ccl = reason is not None
        self._ccl_fallback_reason = reason
        self._accel_type = accel_type
        self._local_accel_type = (
            spec.peers[rank].accelerator_type
            if 0 <= rank < len(spec.peers)
            else accel_type
        )
        self._accel_ccl_backend = (
            AcceleratorUtil.get_ccl_backend(accel_type) if reason is None else None
        )
        self._log_static_ccl_choice(
            self._logger, self._group_name, accel_type, self._accel_ccl_backend, reason
        )
        self._cpu_plane: CPUTensorGroup | None = None
        self._accel_plane: AccelPlane | None = None
        self._store: Store | None = None
        self._aborted = False
        self._closed = False
        self._abort_reason: str | None = None
        self._abort_lock = threading.Lock()
        self._abort_event = threading.Event()
        self._ipc_state_lock = threading.Lock()
        self._device_ipc_sessions: dict[
            tuple[str, int, int], DeviceIpcSlabSession | None
        ] = {}
        self._bounce_buffers: dict[tuple[str, int, str, bool], list[torch.Tensor]] = {}
        self._transport_id = (
            f"{self._group_name}#p{os.getpid()}-r{rank}"
            f"-t{next(Transport._instance_counter)}"
        )

    @staticmethod
    def _ccl_disabled_by_config(accel_type: AcceleratorType) -> bool:
        """Whether the job-wide collective config forces host staging."""
        field = AcceleratorUtil.get_ccl_disable_config_field(accel_type)
        if field is None:
            return False
        from ..cluster import Cluster

        config = Cluster().collective_config
        return config is not None and bool(getattr(config, field))

    @staticmethod
    def _group_shares_accelerator(peers: tuple[PeerSpec, ...]) -> bool:
        """Whether two peers sit on one physical accelerator.

        Missing device identity counts as shared: the pair cannot be proven
        distinct, so it must not silently enter a device CCL.
        """
        seen: set[int] = set()
        for peer in peers:
            devices = peer.global_accelerator_ids
            if not devices:
                return True
            for device in devices:
                if device in seen:
                    return True
                seen.add(device)
        return False

    @staticmethod
    def _log_static_ccl_choice(
        logger: logging.Logger,
        group_name: str,
        accel_type: AcceleratorType,
        backend: str | None,
        reason: str | None,
    ) -> None:
        """Log the static backend choice, deduplicating unexpected degradation."""
        if reason is None:
            logger.debug(
                "Transport group %s uses %s (accelerator_type=%s)",
                group_name,
                backend,
                accel_type,
            )
            return
        level = logging.WARNING if reason == "build_unavailable" else logging.DEBUG
        if level == logging.WARNING:
            key = (accel_type, reason)
            with _warned_ccl_reasons_lock:
                if key in _warned_ccl_reasons:
                    return
                _warned_ccl_reasons.add(key)
        logger.log(
            level,
            "Transport group %s uses CPU host staging (accelerator_type=%s, reason=%s)",
            group_name,
            accel_type,
            reason,
        )

    @property
    def is_initialized(self) -> bool:
        """Return whether the CPU transport plane is connected."""
        return self._is_initialized

    @property
    def is_aborted(self) -> bool:
        """Return whether this transport has been aborted out-of-band."""
        return self._aborted

    @property
    def abort_reason(self) -> str | None:
        """Return the reason recorded when this transport was aborted."""
        return self._abort_reason

    @property
    def is_broken(self) -> bool:
        """Return whether the underlying transport was aborted or has failed sockets."""
        cpu_plane = self._cpu_plane
        return self._aborted or (cpu_plane is not None and cpu_plane.is_broken)

    def abort(self, reason: str = "peer dead") -> None:
        """Abort accelerator CCL and CPU sockets out-of-band without blocking on peers."""
        with self._abort_lock:
            if self._aborted:
                return
            self._aborted = True
            self._abort_reason = reason
            self._abort_event.set()
            emit_scheduler_trace(
                "tr_abort",
                transport_id=self._transport_id,
                group_name=self._group_name,
                reason=reason,
            )
            accel_plane = self._accel_plane
            cpu_plane = self._cpu_plane
        if accel_plane is not None:
            accel_plane.abort()
        if cpu_plane is not None:
            cpu_plane.abort()

    @property
    def has_accel_ccl(self) -> bool:
        """Return whether direct multi-rank accelerator CCL is available."""
        return not self._no_accel_ccl

    @property
    def supports_native_tensor_ipc(self) -> bool:
        """Return whether same-device transfers use native per-tensor IPC handles.

        Prefers a persistent :class:`DeviceIpcRuntime` slab runtime when the
        accelerator exposes one, avoiding per-transfer handle export/import
        overhead while keeping per-lane CPU-SHM fallback.
        """
        if AcceleratorUtil.get_device_ipc_runtime(self._accel_type) is not None:
            return False
        return AcceleratorUtil.supports_tensor_ipc(self._accel_type)

    def _supports_cached_pinned_host_memory(self) -> bool:
        """Return whether CPU reads from page-locked host buffers are cacheable."""
        accel_type = self._local_accel_type
        if accel_type == AcceleratorType.NO_ACCEL:
            accel_type, _ = AccelPlane.detect_host_ccl()
        return AcceleratorUtil.supports_cached_pinned_host_memory(accel_type)

    @property
    def device_ipc_slab_disabled(self) -> bool:
        """Return whether all negotiated device-IPC lanes fell back to CPU-SHM."""
        with self._ipc_state_lock:
            return bool(self._device_ipc_sessions) and all(
                session is None for session in self._device_ipc_sessions.values()
            )

    @staticmethod
    def _clamp_pow2(value: int, min_bytes: int, max_bytes: int) -> int:
        if value <= min_bytes:
            return min_bytes
        if value >= max_bytes:
            return max_bytes
        return 1 << (value.bit_length() - 1)

    def preferred_slab_bytes(
        self,
        device: torch.device,
        *,
        same_device_ipc: bool = False,
    ) -> int:
        """Return the coalescing slab cap for ``device`` on this transport.

        Pool-backed paths (non-native raw device-IPC slabs and non-CCL host
        bounce) align to their 32 MiB pipeline pool. Direct high-speed device
        paths (CCL and native tensor IPC) scale with device HBM capacity
        (``total // 512``) clamped to live free headroom (``free // 32``),
        rounded down to a power of two in ``[16 MiB, 512 MiB]``.
        """
        if same_device_ipc:
            if not self.supports_native_tensor_ipc:
                return int(self.DEVICE_IPC_SLAB_BYTES)
        elif self._no_accel_ccl:
            return self._POOL_SLAB_BYTES

        if device.type == "cpu":
            return self._POOL_SLAB_BYTES
        mem_info = AccelPlane.mem_get_info(device)
        if mem_info is None:
            return self._POOL_SLAB_BYTES
        free_bytes, total_bytes = mem_info
        target = min(total_bytes // 512, free_bytes // 32)
        return self._clamp_pow2(target, self._MIN_SLAB_BYTES, self._MAX_SLAB_BYTES)

    @property
    def cpu_plane(self) -> CPUTensorGroup:
        """Return the initialized :class:`CPUTensorGroup`."""
        if self._cpu_plane is None:
            raise TransportError(f"Transport {self._group_name} is not initialized.")
        return self._cpu_plane

    @property
    def accel_plane(self) -> AccelPlane:
        """Return the :class:`AccelPlane` attached to this transport."""
        if self._accel_plane is None:
            raise TransportError(f"Transport {self._group_name} is not initialized.")
        return self._accel_plane

    @property
    def codec(self) -> BinaryFrameCodec:
        """Return the :class:`BinaryFrameCodec` bound to this transport."""
        return self._codec

    def init(
        self,
        *,
        store: Store,
        timeout: timedelta,
        handshake_timeout: timedelta | None = None,
        pg_group_name: str | None = None,
        options: ConnectionOptions | None = None,
        abort_event: _AbortFlag | None = None,
    ) -> None:
        """Initialize the CPU plane immediately and prepare the accelerator CCL plane.

        HCCL groups are created eagerly so every rank can agree on a host-staging
        fallback before the first transfer. Other accelerator CCL backends stay
        lazy and are created on first accelerator use.
        """
        with self._abort_lock:
            if self._is_initialized or self._init_in_progress:
                raise TransportError(
                    f"Transport {self._group_name} has already been initialized."
                )
            if self._aborted or self._closed:
                raise TransportError(
                    f"Transport {self._group_name} was aborted or closed before init: {self._abort_reason}"
                )
            if abort_event is not None and abort_event.is_set():
                self._aborted = True
                self._abort_reason = "aborted before init"
                self._abort_event.set()
                raise TransportError(
                    f"Transport {self._group_name} was aborted before init."
                )
            self._init_in_progress = True

        try:
            effective_name = pg_group_name or self._group_name
            connect_timeout = handshake_timeout or timeout
            store.set_timeout(connect_timeout)
            advertised_ip = (
                self._spec.peers[self._rank].ip
                if 0 <= self._rank < len(self._spec.peers)
                else None
            )
            local_ip = SocketStreamIO.resolve_local_ip(advertised_ip)
            cpu_store = dist.PrefixStore(  # pyright: ignore[reportPrivateImportUsage]
                f"rlinf_cpu_{effective_name}", store
            )

            # Combine local abort_event and optional caller abort_event so either
            # unblocks CPUTensorGroup eager connect immediately.
            class _CombinedAbortEvent:
                def __init__(self, a: threading.Event, b: _AbortFlag | None) -> None:
                    self._a = a
                    self._b = b

                def is_set(self) -> bool:
                    return self._a.is_set() or (
                        self._b is not None and self._b.is_set()
                    )

            combined_abort: _AbortFlag = (
                self._abort_event
                if abort_event is None
                else _CombinedAbortEvent(self._abort_event, abort_event)
            )
            cpu_plane = CPUTensorGroup(
                store=cpu_store,
                rank=self._rank,
                world_size=self._world_size,
                num_channels=self._num_channels,
                group_name=effective_name,
                timeout=timeout,
                connect_timeout_s=connect_timeout.total_seconds(),
                local_ip=local_ip,
                logger=self._logger,
                abort_event=combined_abort,
            )
            accel_plane: AccelPlane | None = AccelPlane(
                rank=self._rank,
                world_size=self._world_size,
                num_channels=self._num_channels,
                group_name=effective_name,
                accel_type=self._accel_type,
                ccl_backend=self._accel_ccl_backend,
                store=store,
                timeout=timeout,
                handshake_timeout=handshake_timeout,
                options=options or self._spec.options,
                logger=self._logger,
            )
            if self._accel_ccl_backend == "hccl":
                try:
                    hccl_ready = accel_plane.initialize_with_fallback(
                        agreement_timeout=connect_timeout
                    )
                except BaseException:
                    cpu_plane.close()
                    accel_plane.shutdown(peer_dead=True)
                    raise
                if not hccl_ready:
                    self._no_accel_ccl = True
                    self._accel_ccl_backend = None
                    self._ccl_fallback_reason = "runtime_init_failed"
                    accel_plane = None
            reason = ""
            with self._abort_lock:
                if (
                    self._aborted
                    or self._closed
                    or (abort_event is not None and abort_event.is_set())
                ):
                    aborted_during_init = True
                    reason = self._abort_reason or "aborted during init"
                else:
                    aborted_during_init = False
                    self._store = store
                    self._cpu_plane = cpu_plane
                    self._accel_plane = accel_plane
                    self._is_initialized = True
                    emit_scheduler_trace(
                        "tr_init",
                        transport_id=self._transport_id,
                        group_name=self._group_name,
                    )
            if aborted_during_init:
                cpu_plane.close()
                if accel_plane is not None:
                    accel_plane.shutdown(peer_dead=True)
                raise TransportError(
                    f"Transport {self._group_name} was aborted during init: {reason}"
                )
        finally:
            with self._abort_lock:
                self._init_in_progress = False

    def _validate_channel(self, channel_id: int) -> CPUTensorGroup:
        if self._aborted:
            raise TransportError(
                f"Transport {self._group_name} was aborted: {self._abort_reason}"
            )
        cpu_plane = self._cpu_plane
        if not self._is_initialized or cpu_plane is None:
            raise TransportError(f"Transport {self._group_name} is not initialized.")
        if channel_id < 0 or channel_id >= self._num_channels:
            raise ValueError(
                f"Invalid channel_id {channel_id}; expected [0, {self._num_channels - 1}]."
            )
        return cpu_plane

    def _require_accel_plane(self) -> AccelPlane:
        accel_plane = self._accel_plane
        if accel_plane is None:
            raise TransportError(f"Transport {self._group_name} is not initialized.")
        return accel_plane

    def sync_and_check_abort(self, device: torch.device) -> None:
        """Synchronize the accelerator stream once and raise if aborted out-of-band.

        ``ProcessGroupNCCL`` returns ``work=None`` for ``asyncOp=False`` and only
        enqueues a stream op without blocking the host CPU, and CPU-staged
        accelerator receives copy via ``non_blocking=True``. Synchronizing once
        per logical transfer preserves pipelining while making results visible
        across streams and catching out-of-band ``pg.abort()`` before return.
        """
        if device.type != "cpu":
            try:
                AccelPlane.sync_current_stream(device)
            except TransportError:
                raise
            except Exception as error:
                self.abort(reason=f"stream synchronize failed: {error}")
                raise TransportError(
                    f"Transport {self._group_name} stream synchronize failed: {error}"
                ) from error
        if self._aborted:
            raise TransportError(
                f"Transport {self._group_name} was aborted during transfer: {self._abort_reason}"
            )

    def send_bytes(
        self,
        data: bytes | bytearray | memoryview,
        channel_id: int = 0,
        *,
        sync_ack: bool = False,
    ) -> None:
        """Send a variable-length byte frame to the peer on ``channel_id``."""
        cpu_plane = self._validate_channel(channel_id)
        try:
            cpu_plane.send_channels[channel_id].send_bytes(
                data, dst_rank=self._peer_rank, sync_ack=sync_ack
            )
        except Exception as exc:
            self.abort(reason=f"send_bytes failed: {exc}")
            raise TransportError(
                f"Transport send_bytes failed on {self._group_name}: {exc}"
            ) from exc
        if self._aborted:
            raise TransportError(
                f"Transport {self._group_name} was aborted during send_bytes: {self._abort_reason}"
            )

    def send_bytes_chunks(
        self,
        chunks: Sequence[bytes | bytearray | memoryview],
        channel_id: int = 0,
        *,
        sync_ack: bool = False,
    ) -> None:
        """Send multiple byte chunks as one variable-length frame on ``channel_id``."""
        cpu_plane = self._validate_channel(channel_id)
        try:
            cpu_plane.send_channels[channel_id].send_bytes_chunks(
                chunks, dst_rank=self._peer_rank, sync_ack=sync_ack
            )
        except Exception as exc:
            self.abort(reason=f"send_bytes_chunks failed: {exc}")
            raise TransportError(
                f"Transport send_bytes_chunks failed on {self._group_name}: {exc}"
            ) from exc
        if self._aborted:
            raise TransportError(
                f"Transport {self._group_name} was aborted during send_bytes_chunks: {self._abort_reason}"
            )

    def recv_bytes(self, channel_id: int = 0) -> bytearray:
        """Receive a variable-length byte frame from the peer on ``channel_id``."""
        cpu_plane = self._validate_channel(channel_id)
        try:
            result = cpu_plane.recv_channels[channel_id].recv_bytes(
                src_rank=self._peer_rank
            )
        except Exception as exc:
            self.abort(reason=f"recv_bytes failed: {exc}")
            raise TransportError(
                f"Transport recv_bytes failed on {self._group_name}: {exc}"
            ) from exc
        if self._aborted:
            raise TransportError(
                f"Transport {self._group_name} was aborted during recv_bytes: {self._abort_reason}"
            )
        return result

    def recv_bytes_decode(
        self,
        decoder: Callable[[memoryview], Any],
        channel_id: int = 0,
    ) -> Any:
        """Receive a byte frame on ``channel_id`` and decode directly from its buffer."""
        cpu_plane = self._validate_channel(channel_id)
        try:
            result = cpu_plane.recv_channels[channel_id].recv_bytes_decode(
                src_rank=self._peer_rank,
                decoder=decoder,
            )
        except _DecoderError as exc:
            raise exc.original from None
        except Exception as exc:
            self.abort(reason=f"recv_bytes_decode failed: {exc}")
            raise TransportError(
                f"Transport recv_bytes_decode failed on {self._group_name}: {exc}"
            ) from exc
        if self._aborted:
            raise TransportError(
                f"Transport {self._group_name} was aborted during recv_bytes_decode: {self._abort_reason}"
            )
        return result

    def recv_reply_bytes(self, channel_id: int = 0) -> bytearray:
        """Receive a reverse reply frame on the outgoing ``send_channels[channel_id]`` socket."""
        cpu_plane = self._validate_channel(channel_id)
        try:
            result = cpu_plane.send_channels[channel_id].recv_reply_bytes(
                dst_rank=self._peer_rank
            )
        except Exception as exc:
            self.abort(reason=f"recv_reply_bytes failed: {exc}")
            raise TransportError(
                f"Transport recv_reply_bytes failed on {self._group_name}: {exc}"
            ) from exc
        if self._aborted:
            raise TransportError(
                f"Transport {self._group_name} was aborted during recv_reply_bytes: {self._abort_reason}"
            )
        return result

    def send_reply_bytes(
        self,
        data: bytes | bytearray | memoryview,
        channel_id: int = 0,
    ) -> None:
        """Send a reverse reply frame on the incoming ``recv_channels[channel_id]`` socket."""
        cpu_plane = self._validate_channel(channel_id)
        try:
            cpu_plane.recv_channels[channel_id].send_reply_bytes(
                data, src_rank=self._peer_rank
            )
        except Exception as exc:
            self.abort(reason=f"send_reply_bytes failed: {exc}")
            raise TransportError(
                f"Transport send_reply_bytes failed on {self._group_name}: {exc}"
            ) from exc
        if self._aborted:
            raise TransportError(
                f"Transport {self._group_name} was aborted during send_reply_bytes: {self._abort_reason}"
            )

    def get_ready_send_socket(self, channel_id: int) -> socket.socket | None:
        """Return an already-connected outgoing socket for ``channel_id``, if any."""
        if self._cpu_plane is None:
            return None
        return self._cpu_plane.get_ready_outgoing_socket(self._peer_rank, channel_id)

    def peek_recv_inline_ready(
        self, channel_id: int, magic: bytes, max_bytes: int
    ) -> bool:
        """Return ``True`` when a complete inline frame starting with ``magic`` is buffered."""
        if self._cpu_plane is None:
            return False
        return self._cpu_plane.peek_incoming_inline_ready(
            self._peer_rank, channel_id, magic, max_bytes
        )

    def register_recv_socket_callback(
        self,
        channel_id: int,
        callback: Callable[[socket.socket | None], None],
    ) -> tuple[socket.socket | None, bool]:
        """Return ``(sock, closed)`` if ready, else register ``callback`` for ``channel_id``."""
        if self._cpu_plane is None:
            return None, True
        return self._cpu_plane.register_incoming_socket_callback(
            self._peer_rank, channel_id, callback
        )

    def unregister_recv_socket_callback(
        self,
        channel_id: int,
        callback: Callable[[socket.socket | None], None],
    ) -> None:
        """Unregister a previously registered incoming-socket callback."""
        if self._cpu_plane is None:
            return
        self._cpu_plane.unregister_incoming_socket_callback(
            self._peer_rank, channel_id, callback
        )

    def send(
        self,
        tensor: torch.Tensor,
        device: str,
        channel_id: int,
        async_op: bool = False,
        sync_ack: bool = False,
    ) -> Work | SocketDistWork | None:
        """Send ``tensor`` over the CPU or accelerator plane."""
        cpu_plane = self._validate_channel(channel_id)
        is_accel = device != self.CPU
        if is_accel and not self._no_accel_ccl:
            accel_plane = self._require_accel_plane()
            try:
                work: Work | SocketDistWork | None = accel_plane.send(
                    tensor, channel_id, async_op=async_op
                )
            except Exception as exc:
                self.abort(reason=f"accel send failed: {exc}")
                raise TransportError(
                    f"Transport accel send failed on {self._group_name}: {exc}"
                ) from exc
            if not async_op and self._aborted:
                raise TransportError(
                    f"Transport {self._group_name} was aborted during accel send: {self._abort_reason}"
                )
            return work

        wire_tensor = (
            AccelPlane.stage_to_cpu(
                tensor, pinned=self._supports_cached_pinned_host_memory()
            )
            if (is_accel and self._no_accel_ccl)
            else tensor
        )
        try:
            work = cpu_plane.send_channels[channel_id].broadcast(
                wire_tensor,
                src=self._rank,
                async_op=async_op,
                sync_ack=sync_ack,
            )
        except Exception as exc:
            self.abort(reason=f"CPU send failed: {exc}")
            raise TransportError(
                f"Transport CPU send failed on {self._group_name}: {exc}"
            ) from exc
        if not async_op and self._aborted:
            raise TransportError(
                f"Transport {self._group_name} was aborted during CPU send: {self._abort_reason}"
            )
        return work

    def recv(
        self,
        tensor: torch.Tensor,
        device: str,
        channel_id: int,
        async_op: bool = False,
    ) -> tuple[Work | SocketDistWork | None, torch.Tensor]:
        """Receive into ``tensor`` over the CPU or accelerator plane.

        Returns ``(raw_work_or_None, staged_buffer)``. When ``self._no_accel_ccl``
        and ``device != "cpu"``, ``staged_buffer`` is a pinned host buffer that
        must be copied back into ``tensor`` once the transfer completes.
        """
        cpu_plane = self._validate_channel(channel_id)
        is_accel = device != self.CPU
        if is_accel and not self._no_accel_ccl:
            accel_plane = self._require_accel_plane()
            try:
                work: Work | SocketDistWork | None = accel_plane.recv(
                    tensor, channel_id, async_op=async_op
                )
            except Exception as exc:
                self.abort(reason=f"accel recv failed: {exc}")
                raise TransportError(
                    f"Transport accel recv failed on {self._group_name}: {exc}"
                ) from exc
            if not async_op and self._aborted:
                raise TransportError(
                    f"Transport {self._group_name} was aborted during accel recv: {self._abort_reason}"
                )
            return work, tensor

        recv_tensor = (
            AccelPlane.empty_pinned(tensor.shape, tensor.dtype, tensor.device.type)
            if (is_accel and self._no_accel_ccl)
            else tensor
        )
        try:
            work = cpu_plane.recv_channels[channel_id].broadcast(
                recv_tensor,
                src=self._peer_rank,
                async_op=async_op,
            )
        except Exception as exc:
            self.abort(reason=f"CPU recv failed: {exc}")
            raise TransportError(
                f"Transport CPU recv failed on {self._group_name}: {exc}"
            ) from exc
        if not async_op and self._aborted:
            raise TransportError(
                f"Transport {self._group_name} was aborted during CPU recv: {self._abort_reason}"
            )
        if not async_op and is_accel and self._no_accel_ccl:
            self.copy_staged_to_accel(device, tensor, recv_tensor)
            return work, tensor
        return work, recv_tensor

    def broadcast(
        self,
        tensor: torch.Tensor,
        device: str,
        channel_id: int,
        src: int,
        async_op: bool = False,
        sync_ack: bool = False,
    ) -> tuple[Work | SocketDistWork | None, torch.Tensor]:
        """Broadcast ``tensor`` from ``src`` over the CPU or accelerator plane."""
        cpu_plane = self._validate_channel(channel_id)
        is_accel = device != self.CPU
        if is_accel and not self._no_accel_ccl:
            accel_plane = self._require_accel_plane()
            try:
                work: Work | SocketDistWork | None = accel_plane.broadcast(
                    tensor, channel_id, src=src, async_op=async_op
                )
            except Exception as exc:
                self.abort(reason=f"accel broadcast failed: {exc}")
                raise TransportError(
                    f"Transport accel broadcast failed on {self._group_name}: {exc}"
                ) from exc
            if not async_op and self._aborted:
                raise TransportError(
                    f"Transport {self._group_name} was aborted during accel broadcast: {self._abort_reason}"
                )
            return work, tensor

        broadcast_tensor = tensor
        if is_accel and self._no_accel_ccl:
            if self._rank == src:
                broadcast_tensor = AccelPlane.stage_to_cpu(
                    tensor, pinned=self._supports_cached_pinned_host_memory()
                )
            else:
                broadcast_tensor = AccelPlane.empty_pinned(
                    tensor.shape, tensor.dtype, tensor.device.type
                )
        try:
            work = cpu_plane.collective_channels[channel_id].broadcast(
                broadcast_tensor,
                src=src,
                async_op=async_op,
                sync_ack=sync_ack,
            )
        except Exception as exc:
            self.abort(reason=f"CPU broadcast failed: {exc}")
            raise TransportError(
                f"Transport CPU broadcast failed on {self._group_name}: {exc}"
            ) from exc
        if not async_op and self._aborted:
            raise TransportError(
                f"Transport {self._group_name} was aborted during CPU broadcast: {self._abort_reason}"
            )
        if not async_op and is_accel and self._no_accel_ccl and self._rank != src:
            self.copy_staged_to_accel(device, tensor, broadcast_tensor)
            return work, tensor
        return work, broadcast_tensor

    def _disable_device_ipc_session(self, session_key: tuple[str, int, int]) -> None:
        """Mark ``session_key`` as fallen back to CPU-SHM without disturbing other lanes."""
        with self._ipc_state_lock:
            if not self._closed and self._device_ipc_sessions.get(session_key) is None:
                self._device_ipc_sessions[session_key] = None

    def _resolve_accel_channel(
        self,
        channel_id: int,
        *,
        collective: bool,
        is_send: bool,
        src_rank: int,
    ) -> tuple[CPUTensorChannel, int, str]:
        assert self._cpu_plane is not None
        if collective:
            chan = self._cpu_plane.collective_channels[channel_id]
            peer_rank = (1 - src_rank) if is_send else src_rank
            lane = f"bcast_{src_rank}"
            return chan, peer_rank, lane
        chan = (
            self._cpu_plane.send_channels[channel_id]
            if is_send
            else self._cpu_plane.recv_channels[channel_id]
        )
        lane = "p2p_tx" if is_send else "p2p_rx"
        return chan, self._peer_rank, lane

    @staticmethod
    def _alloc_bounce_buffer(
        size_bytes: int, device_type: str, *, pinned: bool = True
    ) -> torch.Tensor:
        if device_type == "cpu" or not pinned:
            return torch.empty((size_bytes,), dtype=torch.uint8)
        try:
            return AccelPlane.empty_pinned((size_bytes,), torch.uint8, device_type)
        except RuntimeError:
            return torch.empty((size_bytes,), dtype=torch.uint8)

    def _get_bounce_buffers(
        self,
        lane: str,
        channel_id: int,
        num_slots: int,
        needed_bytes: int,
        device_type: str,
        *,
        pinned: bool = True,
    ) -> list[torch.Tensor]:
        """Return ``num_slots`` reusable host uint8 buffers (pinned or pageable)."""
        assert self._cpu_plane is not None
        max_slot = self._cpu_plane.shm_stream_chunk_bytes
        alloc_size = min(max(needed_bytes, 1), max_slot)
        key = (lane, channel_id, device_type, pinned)
        with self._ipc_state_lock:
            bufs = list(self._bounce_buffers.get(key, ()))
        changed = False
        while len(bufs) < num_slots:
            bufs.append(
                self._alloc_bounce_buffer(alloc_size, device_type, pinned=pinned)
            )
            changed = True
        for i in range(num_slots):
            if bufs[i].numel() < alloc_size:
                bufs[i] = self._alloc_bounce_buffer(
                    alloc_size, device_type, pinned=pinned
                )
                changed = True
        if changed:
            with self._ipc_state_lock:
                self._bounce_buffers[key] = list(bufs)
        return bufs[:num_slots]

    def _send_accel_via_cpu_bounce(
        self,
        tensor: torch.Tensor,
        chan: CPUTensorChannel,
        dst_rank: int,
        lane: str,
        channel_id: int,
        *,
        sync_ack: bool = False,
    ) -> None:
        """Stream one accelerator (or CPU) tensor over host bounce buffers."""
        assert self._cpu_plane is not None
        src_u8 = SlabCodec.as_contiguous_u8(tensor)
        nbytes = src_u8.numel()
        if nbytes == 0:
            chan.send_stream(0, (), dst_rank=dst_rank, sync_ack=sync_ack)
            return

        chunk_bytes = self._cpu_plane.shm_stream_chunk_bytes
        src_dev = src_u8.device
        if src_dev.type == "cpu":
            raw_mv = src_u8.numpy().data.cast("B")
            chan.send_stream(
                nbytes,
                (
                    raw_mv[off : min(off + chunk_bytes, nbytes)]
                    for off in range(0, nbytes, chunk_bytes)
                ),
                dst_rank=dst_rank,
                chunk_bytes=chunk_bytes,
                sync_ack=sync_ack,
            )
            return

        AccelPlane.set_current_device(src_dev)
        num_chunks = (nbytes + chunk_bytes - 1) // chunk_bytes
        # Skip pinned TX bounce when CPU reads from pinned host memory are
        # uncached/write-combining; a single pageable slot lets chunk 0 enter
        # SHM immediately so receiver H2D overlaps sender chunk 1 D2H.
        tx_pinned = self._supports_cached_pinned_host_memory()
        num_slots = min(SlabCodec.PIPELINE_DEPTH, num_chunks) if tx_pinned else 1
        tx_bufs = self._get_bounce_buffers(
            lane,
            channel_id,
            num_slots,
            min(nbytes, chunk_bytes),
            src_dev.type,
            pinned=tx_pinned,
        )
        tx_mvs = [buf.numpy().data.cast("B") for buf in tx_bufs]
        tx_events = (
            [AccelPlane.create_event(src_dev) for _ in range(num_slots)]
            if tx_pinned
            else [None]
        )
        recorded_slots: set[int] = set()

        def _enqueue_d2h(chunk_idx: int, slot: int) -> None:
            off = chunk_idx * chunk_bytes
            take = min(chunk_bytes, nbytes - off)
            host_dst = tx_bufs[slot][:take]
            use_nb = tx_pinned and host_dst.is_pinned()
            host_dst.copy_(src_u8[off : off + take], non_blocking=use_nb)
            if use_nb:
                ev = tx_events[slot]
                if ev is not None:
                    ev.record()
                    recorded_slots.add(slot)
                else:
                    AccelPlane.sync_current_stream(src_dev)

        def _iter_chunks() -> Iterator[memoryview]:
            if num_slots == 1:
                for chunk_idx in range(num_chunks):
                    _enqueue_d2h(chunk_idx, 0)
                    if 0 in recorded_slots:
                        ev = tx_events[0]
                        if ev is not None:
                            ev.synchronize()
                        recorded_slots.discard(0)
                    off = chunk_idx * chunk_bytes
                    take = min(chunk_bytes, nbytes - off)
                    yield tx_mvs[0][:take]
                return

            _enqueue_d2h(0, 0)
            for chunk_idx in range(num_chunks):
                cur_slot = chunk_idx % num_slots
                if chunk_idx + 1 < num_chunks:
                    _enqueue_d2h(chunk_idx + 1, (chunk_idx + 1) % num_slots)
                if cur_slot in recorded_slots:
                    ev = tx_events[cur_slot]
                    if ev is not None:
                        ev.synchronize()
                    recorded_slots.discard(cur_slot)
                off = chunk_idx * chunk_bytes
                take = min(chunk_bytes, nbytes - off)
                yield tx_mvs[cur_slot][:take]

        try:
            chan.send_stream(
                nbytes,
                _iter_chunks(),
                dst_rank=dst_rank,
                chunk_bytes=chunk_bytes,
                sync_ack=sync_ack,
            )
        except BaseException:
            # Drain any prefetched async D2H DMA before unwinding so cached
            # pinned bounce buffers stay valid until DMA ends.
            for slot in list(recorded_slots):
                ev = tx_events[slot]
                if ev is not None:
                    with contextlib.suppress(Exception):
                        ev.synchronize()
            raise
        else:
            for slot in list(recorded_slots):
                ev = tx_events[slot]
                if ev is not None:
                    ev.synchronize()
        finally:
            recorded_slots.clear()

    def _recv_accel_via_cpu_bounce(
        self,
        dst: torch.Tensor,
        chan: CPUTensorChannel,
        src_rank: int,
        lane: str,
        channel_id: int,
    ) -> None:
        """Receive one accelerator (or CPU) tensor from double-buffered pinned host bounce."""
        assert self._cpu_plane is not None
        nbytes = dst.numel() * dst.element_size()
        if nbytes == 0:
            chan.recv_stream(
                0,
                src_rank=src_rank,
                get_chunk_buf=lambda _i, _n: memoryview(b""),
                on_chunk_ready=lambda _i, _o, _n: None,
            )
            return

        chunk_bytes = self._cpu_plane.shm_stream_chunk_bytes
        contig = dst.is_contiguous() and not dst.is_conj() and not dst.is_neg()
        if contig:
            dst_owner = dst.detach().reshape(-1).view(torch.uint8)
            tmp_dst: torch.Tensor | None = None
        else:
            tmp_dst = torch.empty(dst.shape, dtype=dst.dtype, device=dst.device)
            dst_owner = tmp_dst.reshape(-1).view(torch.uint8)

        dst_dev = dst.device
        if dst_dev.type == "cpu":
            dst_mv = dst_owner.numpy().data.cast("B")
            cursor = [0]

            def _get_cpu_buf(_idx: int, take: int) -> memoryview:
                off = cursor[0]
                cursor[0] = off + take
                return dst_mv[off : off + take]

            chan.recv_stream(
                nbytes,
                src_rank=src_rank,
                chunk_bytes=chunk_bytes,
                get_chunk_buf=_get_cpu_buf,
                on_chunk_ready=lambda _i, _o, _n: None,
            )
            if tmp_dst is not None:
                with torch.no_grad():
                    dst.copy_(tmp_dst)
            return

        AccelPlane.set_current_device(dst_dev)
        num_chunks = (nbytes + chunk_bytes - 1) // chunk_bytes
        num_slots = min(SlabCodec.PIPELINE_DEPTH, num_chunks)
        rx_bufs = self._get_bounce_buffers(
            lane,
            channel_id,
            num_slots,
            min(nbytes, chunk_bytes),
            dst_dev.type,
            pinned=True,
        )
        rx_mvs = [buf.numpy().data.cast("B") for buf in rx_bufs]
        rx_events = [AccelPlane.create_event(dst_dev) for _ in range(num_slots)]
        recorded_slots: set[int] = set()

        def _get_pinned_buf(chunk_idx: int, take: int) -> memoryview:
            slot = chunk_idx % num_slots
            if slot in recorded_slots:
                ev = rx_events[slot]
                if ev is not None:
                    ev.synchronize()
                recorded_slots.discard(slot)
            return rx_mvs[slot][:take]

        def _on_chunk_ready(chunk_idx: int, off: int, take: int) -> None:
            slot = chunk_idx % num_slots
            host_view = rx_bufs[slot][:take]
            use_nb = host_view.is_pinned()
            dst_owner[off : off + take].copy_(host_view, non_blocking=use_nb)
            if use_nb:
                ev = rx_events[slot]
                if ev is not None:
                    ev.record()
                    recorded_slots.add(slot)
                else:
                    AccelPlane.sync_current_stream(dst_dev)

        try:
            chan.recv_stream(
                nbytes,
                src_rank=src_rank,
                chunk_bytes=chunk_bytes,
                get_chunk_buf=_get_pinned_buf,
                on_chunk_ready=_on_chunk_ready,
            )
        except BaseException:
            for slot in list(recorded_slots):
                ev = rx_events[slot]
                if ev is not None:
                    with contextlib.suppress(Exception):
                        ev.synchronize()
            raise
        else:
            for slot in list(recorded_slots):
                ev = rx_events[slot]
                if ev is not None:
                    ev.synchronize()
        finally:
            recorded_slots.clear()

        if tmp_dst is not None:
            with torch.no_grad():
                dst.copy_(tmp_dst)

    def _register_device_ipc_session(
        self,
        session_key: tuple[str, int, int],
        session: DeviceIpcSlabSession,
    ) -> None:
        """Store an established device IPC session, closing it if shut down."""
        stale: DeviceIpcSlabSession | None = None
        closed = False
        with self._ipc_state_lock:
            if self._closed:
                closed = True
            else:
                stale = self._device_ipc_sessions.get(session_key)
                self._device_ipc_sessions[session_key] = session
        if stale is not None and stale is not session:
            stale.close()
        if closed:
            session.close()
            raise TransportError(
                f"Transport {self._group_name} was closed during device IPC setup."
            )

    def _send_via_device_ipc_or_bounce(
        self,
        tensor: torch.Tensor,
        chan: CPUTensorChannel,
        dst_rank: int,
        lane: str,
        channel_id: int,
        *,
        sync_ack: bool = False,
    ) -> None:
        """Send one same-device tensor via raw device-IPC slabs or CPU-SHM bounce fallback."""
        src_u8 = SlabCodec.as_contiguous_u8(tensor)
        if src_u8.numel() == 0:
            chan.send_bytes(
                self._IPC_HDR_STRUCT.pack(self._IPC_TAG_SHM, 0), dst_rank=dst_rank
            )
            self._send_accel_via_cpu_bounce(
                src_u8, chan, dst_rank, lane, channel_id, sync_ack=sync_ack
            )
            return

        dev = src_u8.device
        sid = dev.index if dev.index is not None else 0
        session_key = (lane, channel_id, sid)
        with self._ipc_state_lock:
            known = session_key in self._device_ipc_sessions
            session = self._device_ipc_sessions.get(session_key)
        if session is not None:
            chan.send_bytes(
                self._IPC_HDR_STRUCT.pack(self._IPC_TAG_DEV_IPC, sid),
                dst_rank=dst_rank,
            )
            session.stream_send(src_u8, chan, dst_rank)
            return

        runtime = (
            None if known else AcceleratorUtil.get_device_ipc_runtime(self._accel_type)
        )
        if runtime is not None:
            # One-time handshake establishing persistent 2 x DEVICE_IPC_SLAB_BYTES slabs.
            slab_bytes = int(self.DEVICE_IPC_SLAB_BYTES)
            chan.send_bytes(
                self._IPC_INIT_STRUCT.pack(self._IPC_TAG_DEV_IPC_INIT, sid, slab_bytes),
                dst_rank=dst_rank,
            )
            peer_probe = self._meta_codec.decode_meta(
                chan.recv_reply_bytes(dst_rank=dst_rank)
            )
            if peer_probe.get("ok"):
                peer_pid = peer_probe.get("pid")
                new_session: DeviceIpcSlabSession | None = None
                try:
                    new_session = DeviceIpcSlabSession.create_tx(
                        runtime=runtime,
                        device=dev,
                        slab_bytes=slab_bytes,
                        peer_pid=peer_pid,
                    )
                except Exception as exc:
                    chan.send_bytes(
                        self._meta_codec.encode_meta({"ok": False}), dst_rank=dst_rank
                    )
                    self._logger.warning(
                        "Device IPC slab export failed on %s (%s); falling back to CPU-SHM.",
                        self._group_name,
                        exc,
                    )
                if new_session is not None:
                    owned_session: DeviceIpcSlabSession | None = new_session
                    try:
                        chan.send_bytes(
                            self._meta_codec.encode_meta(
                                {"ok": True, "keys": [k for _, k in new_session.slabs]}
                            ),
                            dst_rank=dst_rank,
                        )
                        import_ack = self._meta_codec.decode_meta(
                            chan.recv_reply_bytes(dst_rank=dst_rank)
                        )
                        if import_ack.get("ok"):
                            owned_session = None
                            self._register_device_ipc_session(session_key, new_session)
                            new_session.stream_send(src_u8, chan, dst_rank)
                            return
                        self._logger.warning(
                            "Device IPC slab import rejected on %s (%s); falling back to CPU-SHM.",
                            self._group_name,
                            import_ack.get("err", "unknown"),
                        )
                    finally:
                        if owned_session is not None:
                            owned_session.close()
            self._disable_device_ipc_session(session_key)
            self._send_accel_via_cpu_bounce(
                src_u8, chan, dst_rank, lane, channel_id, sync_ack=sync_ack
            )
            return

        if not known:
            self._disable_device_ipc_session(session_key)
        chan.send_bytes(
            self._IPC_HDR_STRUCT.pack(self._IPC_TAG_SHM, 0), dst_rank=dst_rank
        )
        self._send_accel_via_cpu_bounce(
            src_u8, chan, dst_rank, lane, channel_id, sync_ack=sync_ack
        )

    def _recv_via_device_ipc_or_bounce(
        self,
        dst: torch.Tensor,
        chan: CPUTensorChannel,
        src_rank: int,
        lane: str,
        channel_id: int,
    ) -> None:
        """Receive one same-device tensor via raw device-IPC slabs or CPU-SHM fallback."""
        hdr_raw = chan.recv_bytes(src_rank=src_rank)
        tag = int(hdr_raw[0])
        if tag == self._IPC_TAG_DEV_IPC:
            _, sid = self._IPC_HDR_STRUCT.unpack_from(hdr_raw, 0)
            with self._ipc_state_lock:
                session = self._device_ipc_sessions[(lane, channel_id, sid)]
            assert session is not None
            session.stream_recv(dst, chan, src_rank)
            return

        if tag == self._IPC_TAG_DEV_IPC_INIT:
            _, sid, slab_bytes = self._IPC_INIT_STRUCT.unpack_from(hdr_raw, 0)
            session_key = (lane, channel_id, sid)
            runtime = AcceleratorUtil.get_device_ipc_runtime(self._accel_type)
            if runtime is None:
                chan.send_reply_bytes(
                    self._meta_codec.encode_meta({"ok": False}), src_rank=src_rank
                )
                self._disable_device_ipc_session(session_key)
                self._recv_accel_via_cpu_bounce(dst, chan, src_rank, lane, channel_id)
                return

            chan.send_reply_bytes(
                self._meta_codec.encode_meta(
                    {"ok": True, "pid": runtime.get_peer_pid()}
                ),
                src_rank=src_rank,
            )
            keys_msg = self._meta_codec.decode_meta(chan.recv_bytes(src_rank=src_rank))
            if keys_msg.get("ok"):
                new_session: DeviceIpcSlabSession | None = None
                try:
                    new_session = DeviceIpcSlabSession.import_rx(
                        runtime=runtime,
                        device=dst.device,
                        slab_bytes=int(slab_bytes),
                        keys=keys_msg["keys"],
                    )
                except Exception as exc:
                    self._logger.warning(
                        "Device IPC slab import failed on %s (%s); falling back to CPU-SHM.",
                        self._group_name,
                        exc,
                    )
                    chan.send_reply_bytes(
                        self._meta_codec.encode_meta({"ok": False, "err": str(exc)}),
                        src_rank=src_rank,
                    )
                if new_session is not None:
                    self._register_device_ipc_session(session_key, new_session)
                    chan.send_reply_bytes(
                        self._meta_codec.encode_meta({"ok": True}), src_rank=src_rank
                    )
                    new_session.stream_recv(dst, chan, src_rank)
                    return
            self._disable_device_ipc_session(session_key)
            self._recv_accel_via_cpu_bounce(dst, chan, src_rank, lane, channel_id)
            return

        if tag == self._IPC_TAG_SHM:
            self._recv_accel_via_cpu_bounce(dst, chan, src_rank, lane, channel_id)
            return

        raise RuntimeError(
            f"Unexpected device IPC wire tag {tag!r} on group {self._group_name}."
        )

    def send_accel_tensor(
        self,
        tensor: torch.Tensor,
        channel_id: int,
        *,
        same_device_ipc: bool = False,
        collective: bool = False,
        src_rank: int = -1,
        sync_ack: bool = False,
    ) -> None:
        """Send one accelerator tensor over native IPC, raw device-IPC slabs, CCL, or CPU bounce."""
        self._validate_channel(channel_id)
        if tensor.numel() == 0:
            return
        try:
            if same_device_ipc:
                chan, dst_rank, lane = self._resolve_accel_channel(
                    channel_id, collective=collective, is_send=True, src_rank=src_rank
                )
                if self.supports_native_tensor_ipc:
                    AccelPlane.sync_current_stream(tensor.device)
                    handle = AccelPlane.pack_ipc_tensor(tensor)
                    chan.send_bytes(
                        self._meta_codec.encode_meta(handle), dst_rank=dst_rank
                    )
                    chan.recv_reply_bytes(dst_rank=dst_rank)
                    AccelPlane.ipc_collect(tensor.device)
                else:
                    self._send_via_device_ipc_or_bounce(
                        tensor, chan, dst_rank, lane, channel_id, sync_ack=sync_ack
                    )
            elif not self._no_accel_ccl:
                accel_plane = self._require_accel_plane()
                if collective:
                    accel_plane.broadcast(tensor, channel_id, src=src_rank)
                else:
                    accel_plane.send(tensor, channel_id)
            elif collective and self._world_size > 2:
                self.broadcast(
                    tensor,
                    tensor.device.type,
                    channel_id,
                    src=src_rank,
                    sync_ack=sync_ack,
                )
            else:
                chan, dst_rank, lane = self._resolve_accel_channel(
                    channel_id, collective=collective, is_send=True, src_rank=src_rank
                )
                self._send_accel_via_cpu_bounce(
                    tensor, chan, dst_rank, lane, channel_id, sync_ack=sync_ack
                )
        except TransportError:
            raise
        except Exception as exc:
            self.abort(reason=f"accel tensor send failed: {exc}")
            raise TransportError(
                f"Transport accel tensor send failed on {self._group_name}: {exc}"
            ) from exc
        if self._aborted:
            raise TransportError(
                f"Transport {self._group_name} was aborted during accel tensor send: {self._abort_reason}"
            )

    def recv_accel_tensor_into(
        self,
        dst: torch.Tensor,
        channel_id: int,
        *,
        same_device_ipc: bool = False,
        collective: bool = False,
        src_rank: int = -1,
    ) -> None:
        """Receive one accelerator tensor into ``dst`` across IPC, CCL, or CPU bounce."""
        self._validate_channel(channel_id)
        if dst.numel() == 0:
            return
        try:
            if same_device_ipc:
                chan, peer_src, lane = self._resolve_accel_channel(
                    channel_id, collective=collective, is_send=False, src_rank=src_rank
                )
                if self.supports_native_tensor_ipc:
                    handle = self._meta_codec.decode_meta(
                        chan.recv_bytes(src_rank=peer_src)
                    )
                    AccelPlane.unpack_ipc_tensor(handle, dst.device, out=dst)
                    chan.send_reply_bytes(b"\x01", src_rank=peer_src)
                    AccelPlane.ipc_collect(dst.device)
                else:
                    self._recv_via_device_ipc_or_bounce(
                        dst, chan, peer_src, lane, channel_id
                    )
            elif not self._no_accel_ccl:
                accel_plane = self._require_accel_plane()
                if collective:
                    accel_plane.broadcast(dst, channel_id, src=src_rank)
                else:
                    accel_plane.recv(dst, channel_id)
            elif collective and self._world_size > 2:
                self.broadcast(dst, dst.device.type, channel_id, src=src_rank)
            else:
                chan, peer_src, lane = self._resolve_accel_channel(
                    channel_id, collective=collective, is_send=False, src_rank=src_rank
                )
                self._recv_accel_via_cpu_bounce(dst, chan, peer_src, lane, channel_id)
        except TransportError:
            raise
        except Exception as exc:
            self.abort(reason=f"accel tensor recv failed: {exc}")
            raise TransportError(
                f"Transport accel tensor recv failed on {self._group_name}: {exc}"
            ) from exc
        if self._aborted:
            raise TransportError(
                f"Transport {self._group_name} was aborted during accel tensor recv: {self._abort_reason}"
            )

    @contextlib.contextmanager
    def recv_accel_slab(
        self,
        nbytes: int,
        device: torch.device,
        channel_id: int,
        *,
        same_device_ipc: bool = False,
        collective: bool = False,
        src_rank: int = -1,
    ) -> Iterator[torch.Tensor]:
        """Yield a received flat uint8 slab on ``device`` for immediate unpacking.

        On native same-device IPC, yields the mapped remote handle directly so
        unpacking runs with zero extra local slab allocation and a single copy,
        synchronizing and ACKing before releasing the remote handle.
        """
        self._validate_channel(channel_id)
        if same_device_ipc and self.supports_native_tensor_ipc:
            chan, peer_src, _ = self._resolve_accel_channel(
                channel_id, collective=collective, is_send=False, src_rank=src_rank
            )
            try:
                handle = self._meta_codec.decode_meta(
                    chan.recv_bytes(src_rank=peer_src)
                )
                with AccelPlane.open_ipc_tensor(handle, device) as remote_slab:
                    yield remote_slab
                chan.send_reply_bytes(b"\x01", src_rank=peer_src)
                AccelPlane.ipc_collect(device)
            except TransportError:
                raise
            except Exception as exc:
                self.abort(reason=f"accel slab recv failed: {exc}")
                raise TransportError(
                    f"Transport accel slab recv failed on {self._group_name}: {exc}"
                ) from exc
            if self._aborted:
                raise TransportError(
                    f"Transport {self._group_name} was aborted during accel slab recv: {self._abort_reason}"
                )
            return

        local_slab = torch.empty((nbytes,), dtype=torch.uint8, device=device)
        self.recv_accel_tensor_into(
            local_slab,
            channel_id,
            same_device_ipc=same_device_ipc,
            collective=collective,
            src_rank=src_rank,
        )
        yield local_slab

    def copy_staged_to_accel(
        self, device: str, accel_tensor: torch.Tensor, staged_tensor: torch.Tensor
    ) -> torch.Tensor:
        """Copy a staged CPU receive buffer onto ``accel_tensor`` when CCL is disabled."""
        if (
            self._no_accel_ccl
            and device != self.CPU
            and accel_tensor is not staged_tensor
        ):
            accel_tensor.copy_(staged_tensor, non_blocking=True)
            self.sync_and_check_abort(accel_tensor.device)
        return accel_tensor

    def shutdown(self, *, peer_dead: bool = False) -> None:
        """Tear down CPU and accelerator planes idempotently."""
        with self._abort_lock:
            already_closed = self._closed
            self._closed = True
            self._aborted = True
            if self._abort_reason is None:
                self._abort_reason = "peer dead" if peer_dead else "shutdown"
            self._abort_event.set()
            self._is_initialized = False
            cpu_plane = self._cpu_plane
            accel_plane = self._accel_plane
            self._cpu_plane = None
            self._accel_plane = None
            self._store = None
            with self._ipc_state_lock:
                stale_ipc_sessions = [
                    session
                    for session in self._device_ipc_sessions.values()
                    if session is not None
                ]
                self._device_ipc_sessions.clear()
                self._bounce_buffers.clear()
            if not already_closed:
                emit_scheduler_trace(
                    "tr_shutdown",
                    transport_id=self._transport_id,
                    group_name=self._group_name,
                    peer_dead=peer_dead,
                )
        if cpu_plane is not None:
            cpu_plane.close()
        if accel_plane is not None:
            accel_plane.shutdown(peer_dead=peer_dead)
        for session in sorted(
            stale_ipc_sessions, key=lambda s: 0 if s.role == "rx" else 1
        ):
            with contextlib.suppress(Exception):
                session.close()

    def close(self) -> None:
        """Alias for :meth:`shutdown` with ``peer_dead=False``."""
        self.shutdown(peer_dead=False)
