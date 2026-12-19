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

import itertools
import logging
import os
import threading
from collections.abc import Callable, Sequence
from datetime import timedelta
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist

from ..hardware import AcceleratorType, AcceleratorUtil
from ..trace import emit_scheduler_trace
from .accel_plane import AccelPlane
from .codec import BinaryFrameCodec
from .cpu_plane import CPUTensorGroup, SocketStreamIO, _DecoderError
from .errors import TransportError

if TYPE_CHECKING:
    from ..connection.spec import ConnectionOptions, ConnectionSpec, PeerSpec

_warned_ccl_reasons: set[tuple[AcceleratorType, str]] = set()
_warned_ccl_reasons_lock = threading.Lock()


class Transport:
    """Multi-channel transport owning CPU and accelerator data planes."""

    CPU: str = "cpu"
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
        self._accel_ccl_backend = (
            AcceleratorUtil.get_ccl_backend(accel_type) if reason is None else None
        )
        self._log_static_ccl_choice(
            self._logger, self._group_name, accel_type, self._accel_ccl_backend, reason
        )
        self._cpu_plane: CPUTensorGroup | None = None
        self._accel_plane: AccelPlane | None = None
        self._store: dist.Store | None = None
        self._aborted = False
        self._closed = False
        self._abort_reason: str | None = None
        self._abort_lock = threading.Lock()
        self._abort_event = threading.Event()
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
        store: dist.Store,
        timeout: timedelta,
        handshake_timeout: timedelta | None = None,
        pg_group_name: str | None = None,
        options: ConnectionOptions | None = None,
        abort_event: threading.Event | None = None,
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
            cpu_store = dist.PrefixStore(f"rlinf_cpu_{effective_name}", store)

            # Combine local abort_event and optional caller abort_event so either
            # unblocks CPUTensorGroup eager connect immediately.
            class _CombinedAbortEvent:
                def __init__(
                    self, a: threading.Event, b: threading.Event | None
                ) -> None:
                    self._a = a
                    self._b = b

                def is_set(self) -> bool:
                    return self._a.is_set() or (
                        self._b is not None and self._b.is_set()
                    )

            combined_abort: Any = (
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

    def _validate_channel(self, channel_id: int) -> None:
        if self._aborted:
            raise TransportError(
                f"Transport {self._group_name} was aborted: {self._abort_reason}"
            )
        if not self._is_initialized or self._cpu_plane is None:
            raise TransportError(f"Transport {self._group_name} is not initialized.")
        if channel_id < 0 or channel_id >= self._num_channels:
            raise ValueError(
                f"Invalid channel_id {channel_id}; expected [0, {self._num_channels - 1}]."
            )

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
        self._validate_channel(channel_id)
        try:
            self._cpu_plane.send_channels[channel_id].send_bytes(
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
        self._validate_channel(channel_id)
        try:
            self._cpu_plane.send_channels[channel_id].send_bytes_chunks(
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
        self._validate_channel(channel_id)
        try:
            result = self._cpu_plane.recv_channels[channel_id].recv_bytes(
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
        self._validate_channel(channel_id)
        try:
            result = self._cpu_plane.recv_channels[channel_id].recv_bytes_decode(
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
        self._validate_channel(channel_id)
        try:
            result = self._cpu_plane.send_channels[channel_id].recv_reply_bytes(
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
        self._validate_channel(channel_id)
        try:
            self._cpu_plane.recv_channels[channel_id].send_reply_bytes(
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

    def get_ready_send_socket(self, channel_id: int) -> Any | None:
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
        callback: Callable[[Any | None], None],
    ) -> tuple[Any | None, bool]:
        """Return ``(sock, closed)`` if ready, else register ``callback`` for ``channel_id``."""
        if self._cpu_plane is None:
            return None, True
        return self._cpu_plane.register_incoming_socket_callback(
            self._peer_rank, channel_id, callback
        )

    def unregister_recv_socket_callback(
        self,
        channel_id: int,
        callback: Callable[[Any | None], None],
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
    ) -> Any:
        """Send ``tensor`` over the CPU or accelerator plane."""
        self._validate_channel(channel_id)
        is_accel = device != self.CPU
        if is_accel and not self._no_accel_ccl:
            try:
                work = self._accel_plane.send(tensor, channel_id, async_op=async_op)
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
            AccelPlane.stage_to_pinned_cpu(tensor)
            if (is_accel and self._no_accel_ccl)
            else tensor
        )
        try:
            work = self._cpu_plane.send_channels[channel_id].broadcast(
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
    ) -> tuple[Any, torch.Tensor]:
        """Receive into ``tensor`` over the CPU or accelerator plane.

        Returns ``(raw_work_or_None, staged_buffer)``. When ``self._no_accel_ccl``
        and ``device != "cpu"``, ``staged_buffer`` is a pinned host buffer that
        must be copied back into ``tensor`` once the transfer completes.
        """
        self._validate_channel(channel_id)
        is_accel = device != self.CPU
        if is_accel and not self._no_accel_ccl:
            try:
                work = self._accel_plane.recv(tensor, channel_id, async_op=async_op)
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
            work = self._cpu_plane.recv_channels[channel_id].broadcast(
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
            tensor.copy_(recv_tensor, non_blocking=True)
        return work, recv_tensor

    def broadcast(
        self,
        tensor: torch.Tensor,
        device: str,
        channel_id: int,
        src: int,
        async_op: bool = False,
        sync_ack: bool = False,
    ) -> tuple[Any, torch.Tensor]:
        """Broadcast ``tensor`` from ``src`` over the CPU or accelerator plane."""
        self._validate_channel(channel_id)
        is_accel = device != self.CPU
        if is_accel and not self._no_accel_ccl:
            try:
                work = self._accel_plane.broadcast(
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
                broadcast_tensor = AccelPlane.stage_to_pinned_cpu(tensor)
            else:
                broadcast_tensor = AccelPlane.empty_pinned(
                    tensor.shape, tensor.dtype, tensor.device.type
                )
        try:
            work = self._cpu_plane.collective_channels[channel_id].broadcast(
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
            tensor.copy_(broadcast_tensor, non_blocking=True)
        return work, broadcast_tensor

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

    def close(self) -> None:
        """Alias for :meth:`shutdown` with ``peer_dead=False``."""
        self.shutdown(peer_dead=False)
