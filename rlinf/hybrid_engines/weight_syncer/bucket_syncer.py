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

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterable, Iterator
from typing import Any

import torch
from torch.distributed.tensor import DTensor

from rlinf.scheduler import Worker
from rlinf.scheduler.transport import AccelPlane
from rlinf.utils.utils import (
    dtype_size,
    materialize_tensors,
    normalize_device,
    normalize_dtype,
    tensors_record_stream,
)

from .base import RecvFn, SendFn, WeightSyncer


def iter_named_tensor_buckets(
    items: Iterable[tuple[str, torch.Tensor | DTensor]],
    policy_step: int | torch.Tensor,
    version: int | torch.Tensor,
    *,
    bucket_size: int,
    bucket_device: str | torch.device,
    dtype_resolver: Callable[[str, torch.dtype], torch.dtype] | None = None,
    discard_output: bool = False,
) -> Iterator[dict[str, torch.Tensor]]:
    """
    Iterate transport-ready buckets from already-selected named tensors.

    Args:
        - items (Iterable[tuple[str, torch.Tensor | DTensor]]): An iterable of tuples containing parameter names and their corresponding tensors.
        - policy_step (int | torch.Tensor): Learner step carried in the first bucket header.
        - version (int | torch.Tensor): The version of the model weights.
        - bucket_size (int): The maximum threshold (in bytes) of each bucket.
        - bucket_device (str | torch.device): The device to which the buckets will be moved, cpu or accelerator device.
        - dtype_resolver (Callable[[str, torch.dtype], torch.dtype] | None): A function that takes a parameter name and its original dtype,
            and returns the dtype to be used for transport. If None, the original dtype is used.
        - discard_output (bool): Participate in gathers and yield an empty dictionary at each bucket boundary.

    Yields:
        dict[str, torch.Tensor]: A dictionary representing a bucket of parameters to be synchronized.
    """
    metadata_keys = {
        BucketWeightSyncer._TOTAL_BUCKETS_KEY,
        BucketWeightSyncer._SYNCER_VERSION_KEY,
        BucketWeightSyncer._SYNCER_POLICY_STEP_KEY,
    }
    bucket_device = normalize_device(bucket_device)
    prepared_items: list[tuple[str, torch.Tensor | DTensor, torch.dtype]] = []
    currently_hold: int = 0
    bucket_plan: list[list[tuple[str, torch.Tensor | DTensor, torch.dtype]]] = []
    for key, value in items:
        if key in metadata_keys:
            raise ValueError(f"Bucket payload key conflicts with metadata key: {key}")

        transport_dtype = (
            dtype_resolver(key, value.dtype)
            if dtype_resolver is not None
            else value.dtype
        )
        tensor_bytes = value.numel() * dtype_size(transport_dtype)
        if prepared_items and currently_hold + tensor_bytes > bucket_size:
            bucket_plan.append(prepared_items)
            prepared_items = []
            currently_hold = 0
        prepared_items.append((key, value, transport_dtype))
        currently_hold += tensor_bytes
        if currently_hold >= bucket_size:
            bucket_plan.append(prepared_items)
            prepared_items = []
            currently_hold = 0

    if prepared_items:
        bucket_plan.append(prepared_items)
        prepared_items = []
        currently_hold = 0

    if len(bucket_plan) == 0:
        raise ValueError("No parameters to sync")

    for index, bucket_items in enumerate(bucket_plan):
        bucket: dict[str, torch.Tensor] = (
            {
                BucketWeightSyncer._TOTAL_BUCKETS_KEY: torch.tensor(
                    len(bucket_plan), dtype=torch.int32, device=bucket_device
                ),
                BucketWeightSyncer._SYNCER_POLICY_STEP_KEY: torch.as_tensor(
                    policy_step, dtype=torch.int32, device=bucket_device
                ),
                BucketWeightSyncer._SYNCER_VERSION_KEY: torch.as_tensor(
                    version, dtype=torch.int32, device=bucket_device
                ),
            }
            if index == 0 and not discard_output
            else {}
        )
        gathered = materialize_tensors(
            [value for _, value, _ in bucket_items],
            dtypes=[transport_dtype for _, _, transport_dtype in bucket_items],
            discard_output=discard_output,
        )
        if discard_output:
            yield bucket
            continue
        gathered.reverse()
        for key, _, transport_dtype in bucket_items:
            tensor = gathered.pop()
            assert tensor is not None
            if tensor.device != bucket_device or tensor.dtype != transport_dtype:
                use_non_blocking = tensor.device == bucket_device or (
                    tensor.device.type == "cpu" and tensor.is_pinned()
                )
                tensor = tensor.to(
                    device=bucket_device,
                    dtype=transport_dtype,
                    non_blocking=use_non_blocking,
                )
            bucket[key] = tensor
            del tensor
        del gathered
        # Hand off sole ownership before suspending at yield so caller
        # `del bucket` frees device memory before the next materialize call.
        pending = [bucket]
        del bucket
        yield pending.pop()


class BucketWeightSyncer(WeightSyncer):
    """Synchronize model weights by sending state dict tensors in buckets.

    The sender materializes selected tensors, optionally casts floating-point
    tensors to ``bucket_dtype`` for transport, moves them to ``bucket_device``,
    and sends them as dictionaries whose payload entries are parameter or buffer
    names. The receiver applies the received buckets to the target model with
    ``load_state_dict(strict=False)``.

    The first bucket also carries metadata used by the receiver-side protocol:
    ``_TOTAL_BUCKETS_KEY`` stores the number of buckets to receive,
    ``_SYNCER_POLICY_STEP_KEY`` stores the learner step, and
    ``_SYNCER_VERSION_KEY`` stores the weight version associated with the
    transfer. These keys are reserved and must not collide with state dict keys.

    Attributes:
        bucket_size: Target maximum bucket payload size in bytes. A single tensor
            is never split, so an individual payload may exceed this value.
        bucket_dtype: Optional dtype used to transport floating-point tensors.
            Non-floating tensors keep their original dtype.
        bucket_device: Device where bucket payload tensors are staged before
            sending.
        is_agent: Whether to apply agent-specific language-model key rewriting.
        load_instant: Whether the receiver loads each bucket immediately instead
            of staging all buckets on CPU before one final model load.
    """

    _TOTAL_BUCKETS_KEY = "total_buckets"
    _SYNCER_VERSION_KEY = "syncer_version"
    _SYNCER_POLICY_STEP_KEY = "syncer_policy_step"

    def __init__(
        self,
        bucket_size: int,
        bucket_dtype: torch.dtype | str | None,
        bucket_device: str | torch.device,
        is_agent: bool = False,
        load_instant: bool = True,
    ):
        super().__init__()
        self.bucket_size = bucket_size
        self.bucket_dtype = normalize_dtype(bucket_dtype)
        self.bucket_device = normalize_device(bucket_device)
        self.is_agent = is_agent
        self.load_instant = load_instant

    @classmethod
    def strip_metadata(cls, bucket: dict[str, torch.Tensor]) -> None:
        """Remove the bucket count, policy step, and version in place when present."""
        bucket.pop(cls._TOTAL_BUCKETS_KEY, None)
        bucket.pop(cls._SYNCER_POLICY_STEP_KEY, None)
        bucket.pop(cls._SYNCER_VERSION_KEY, None)

    def _bucket_key(self, key: str, has_visual: bool) -> str | None:
        """
        Handle special cases for parameter names when syncing weights.
        If the key contains "_extra_state", it is ignored (returns None).
        If the model has visual components and is an agent, and the key starts with
        "model.language_model.", it is transformed to start with "model." instead.
        Otherwise, the key is returned unchanged.

        Args:
            key (str): The original parameter name.
            has_visual (bool): Indicates if the model has visual components.

        Returns:
            str | None: The transformed parameter name, or None if it should be ignored.
        """
        if "_extra_state" in key:
            return None
        if has_visual and self.is_agent and key.startswith("model.language_model."):
            return "model." + key[len("model.language_model.") :]
        return key

    def _transport_dtype(self, dtype: torch.dtype) -> torch.dtype:
        """
        Determine the dtype for transporting tensors in buckets.
        If it's floating point and a bucket_dtype is specified, use the bucket_dtype.
        Otherwise, use the original dtype.

        Args:
            dtype (torch.dtype): The original dtype of the tensor.

        Returns:
            torch.dtype: The dtype to be used for transporting the tensor.
        """
        if self.bucket_dtype is not None and dtype.is_floating_point:
            return self.bucket_dtype
        return dtype

    def iter_buckets(
        self,
        state_dict: dict[str, torch.Tensor | DTensor],
        policy_step: int | torch.Tensor,
        version: int | torch.Tensor,
        *,
        discard_output: bool = False,
    ) -> Iterator[dict[str, torch.Tensor]]:
        """
        Iterate over the state_dict and yield buckets of parameters that need to be synchronized.

        Args:
            state_dict (dict[str, torch.Tensor | DTensor]): The model's state dictionary. If the tensor is a DTensor,
                it will be materialized to a regular torch.Tensor before being added to the bucket.
            policy_step (int | torch.Tensor): Learner step carried in the first bucket header.
            version (int | torch.Tensor): The version of the model weights being synchronized.
            discard_output (bool): Yield empty buckets after each gather on ranks without a receiver.

        Yields:
            dict[str, torch.Tensor]: A dictionary representing a bucket of parameters to be synchronized.
        """

        has_visual = any(
            "visual." in key
            for key in self.param_names_need_sync_set
            if key in state_dict
        )

        def iter_named_items() -> Iterator[tuple[str, torch.Tensor | DTensor]]:
            for key in self.param_names_need_sync:
                value = state_dict.get(key)
                if value is None:
                    continue
                bucket_key = self._bucket_key(key, has_visual)
                if bucket_key is not None:
                    yield bucket_key, value

        yield from iter_named_tensor_buckets(
            iter_named_items(),
            policy_step,
            version,
            bucket_size=self.bucket_size,
            bucket_device=self.bucket_device,
            dtype_resolver=lambda _, dtype: self._transport_dtype(dtype),
            discard_output=discard_output,
        )

    async def init_sender(
        self,
        state_dict: dict[str, torch.Tensor | DTensor],
        param_names_need_sync: list[str],
        send: SendFn,
        recv: RecvFn | None = None,
        is_sender: bool = True,
    ) -> None:
        """
        Initialize the sender for weight synchronization.

        Args:
            - state_dict (dict[str, torch.Tensor | DTensor]): The model's state dictionary. For BucketWeightSyncer,
                it's not used, just to keep the interface consistent with other syncers.
            - param_names_need_sync (list[str]): A list of parameter names that need to be synchronized.
            - send (SendFn): The function for sender to communicate with the receiver.
            - recv (RecvFn | None): The function for receiver to communicate with the sender.
            - is_sender (bool): Whether this worker is the active weight sender. BucketWeightSyncer ignores
                this flag because the caller's send function already handles sender selection.
        """

        del state_dict, send, recv, is_sender
        self.param_names_need_sync = param_names_need_sync
        self.param_names_need_sync_set = set(param_names_need_sync)
        if not self.param_names_need_sync_set:
            raise ValueError("param_names_need_sync must not be empty")
        self._sender_initialized = True

    async def sync(
        self,
        state_dict: dict[str, torch.Tensor | DTensor],
        send: SendFn,
        policy_step: int | torch.Tensor,
        version: int | torch.Tensor,
        *,
        discard_output: bool = False,
    ) -> None:
        """
        Synchronize the model weights by sending buckets of parameters to the receiver.
        Called by the sender every time the model weights should update after sender/receiver is initialized.

        Args:
            - state_dict (dict[str, torch.Tensor | DTensor]): The model's state dictionary
            - send (SendFn): The function to send synchronized buckets. it should define who sends, how to send, and where to send.
            - policy_step (int | torch.Tensor): Learner step associated with these weights.
            - version (int | torch.Tensor): The version of the model weights being synchronized.
            - discard_output (bool): Pass an empty dictionary to send at each bucket boundary.
        """
        for bucket in self.iter_buckets(
            state_dict, policy_step, version, discard_output=discard_output
        ):
            await send(bucket)
            del bucket

    @staticmethod
    def _build_fast_copy_targets(
        model: torch.nn.Module,
    ) -> dict[str, torch.Tensor] | None:
        """Return a flat parameter/buffer map if ``model`` can bypass ``load_state_dict``.

        Returns ``None`` whenever the model or any submodule overrides
        ``load_state_dict``, ``_load_from_state_dict``, or ``set_extra_state``,
        registers load hooks, holds lazy/meta/subclass tensors, or enables
        PyTorch's swap-tensors conversion mode.
        """
        if torch.__future__.get_swap_module_params_on_conversion():
            return None
        if type(model).load_state_dict is not torch.nn.Module.load_state_dict:
            return None

        target_map: dict[str, torch.Tensor] = {}
        for prefix, mod in model.named_modules(remove_duplicate=False):
            if (
                type(mod)._load_from_state_dict
                is not torch.nn.Module._load_from_state_dict
            ):
                return None
            if type(mod).set_extra_state is not torch.nn.Module.set_extra_state:
                return None
            if mod._load_state_dict_pre_hooks or mod._load_state_dict_post_hooks:
                return None

            key_prefix = f"{prefix}." if prefix else ""
            for name, param in mod._parameters.items():
                if param is None:
                    continue
                if (
                    torch.nn.parameter.is_lazy(param)
                    or param.is_meta
                    or type(param) not in (torch.Tensor, torch.nn.Parameter)
                ):
                    return None
                target_map[f"{key_prefix}{name}"] = param
            for name, buf in mod._buffers.items():
                if buf is None or name in mod._non_persistent_buffers_set:
                    continue
                if (
                    torch.nn.parameter.is_lazy(buf)
                    or buf.is_meta
                    or type(buf) not in (torch.Tensor, torch.nn.Parameter)
                ):
                    return None
                target_map[f"{key_prefix}{name}"] = buf
        return target_map

    @staticmethod
    def _apply_bucket_fast(
        model: torch.nn.Module,
        bucket: dict[str, torch.Tensor],
        target_map: dict[str, torch.Tensor],
        bucket_pinned: list[torch.Tensor],
        pinned_devices: set[torch.device],
        async_sync_devices: set[torch.device],
    ) -> None:
        """Copy bucket tensors directly into ``target_map`` without recursive dict walks."""
        fallback_bucket: dict[str, torch.Tensor] = {}
        # Keep only the last valid entry per target tensor identity so tied
        # parameters (e.g. embed_tokens / lm_head) never alias in _foreach_copy_
        # and preserve sequential load_state_dict last-write-wins order.
        dedup_ops: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for key, value in bucket.items():
            target = target_map.get(key)
            if target is None:
                continue
            if (
                type(value) not in (torch.Tensor, torch.nn.Parameter)
                or value.shape != target.shape
            ):
                fallback_bucket[key] = value
                continue
            dedup_ops[id(target)] = (target, value)

        foreach_groups: dict[
            tuple[torch.device, torch.dtype],
            tuple[list[torch.Tensor], list[torch.Tensor]],
        ] = {}
        with torch.no_grad():
            for target, value in dedup_ops.values():
                same_device = value.device == target.device
                if (
                    same_device
                    and value.dtype == target.dtype
                    and target.device.type != "cpu"
                ):
                    group = foreach_groups.get((target.device, target.dtype))
                    if group is None:
                        group = ([], [])
                        foreach_groups[(target.device, target.dtype)] = group
                    group[0].append(target)
                    group[1].append(value)
                    async_sync_devices.add(target.device)
                    continue
                pinned_h2d = (
                    value.device.type == "cpu"
                    and value.is_pinned()
                    and target.device.type != "cpu"
                )
                target.copy_(value, non_blocking=(same_device or pinned_h2d))
                if pinned_h2d:
                    bucket_pinned.append(value)
                    pinned_devices.add(target.device)
                    async_sync_devices.add(target.device)
                elif same_device and target.device.type != "cpu":
                    async_sync_devices.add(target.device)

            for dsts, srcs in foreach_groups.values():
                if len(dsts) == 1:
                    dsts[0].copy_(srcs[0], non_blocking=True)
                else:
                    try:
                        torch._foreach_copy_(dsts, srcs)  # pyright: ignore[reportPrivateImportUsage]
                    except RuntimeError:
                        for dst, src in zip(dsts, srcs):
                            dst.copy_(src, non_blocking=True)
        if fallback_bucket:
            model.load_state_dict(fallback_bucket, strict=False)

    async def apply(self, model: torch.nn.Module, recv: RecvFn) -> int:
        """
        Apply the synchronized weights to the model by receiving buckets of parameters from the sender.
        Called by the receiver every time the model weights should update after sender/receiver is initialized.

        Args:
            - model (torch.nn.Module): The model to which the synchronized weights will be applied.
            - recv (RecvFn): The function to receive synchronized buckets. it should define who receives, how to receive, and where to receive.

        Returns:
            int: The version of the model weights that have been applied.
        """

        bucket: dict[str, torch.Tensor] = await recv()
        total_buckets = int(bucket.pop(self._TOTAL_BUCKETS_KEY).item())
        policy_step = int(bucket.pop(self._SYNCER_POLICY_STEP_KEY).item())
        applied_version = int(bucket.pop(self._SYNCER_VERSION_KEY).item())

        fallback_keepalive: list[torch.Tensor] = []
        prev_pinned: list[torch.Tensor] = []
        prev_pinned_events: list[Any] = []
        cur_pinned: list[torch.Tensor] = []
        async_sync_devices: set[torch.device] = set()
        current_stream: torch.Stream | None = None
        # NOTE:
        # actually only accel -> accel could return without finishing copy (if non_blocking=False)
        # to simpilify code and keep extensibility, we judge by bucket's device only.
        # we record buckets because bucket's deleted but tensor comes with another stream.
        need_record = (
            self.load_instant and self.bucket_device.type == Worker.torch_device_type
        )
        fast_targets = (
            self._build_fast_copy_targets(model) if self.load_instant else None
        )
        cpu_buffer: dict[str, torch.Tensor] = {}

        def _consume_bucket(cur_bucket: dict[str, torch.Tensor]) -> None:
            nonlocal prev_pinned, prev_pinned_events, cur_pinned
            if self.load_instant:
                if fast_targets is not None:
                    pinned_devs: set[torch.device] = set()
                    self._apply_bucket_fast(
                        model,
                        cur_bucket,
                        fast_targets,
                        cur_pinned,
                        pinned_devs,
                        async_sync_devices,
                    )
                    # Drain the previous bucket's pinned H2D DMAs and drop them
                    # so host pinned memory stays bounded to at most two buckets.
                    for ev in prev_pinned_events:
                        ev.synchronize()
                    prev_pinned_events.clear()
                    prev_pinned.clear()
                    if cur_pinned:
                        new_events: list[Any] = []
                        for dev in pinned_devs:
                            ev = AccelPlane.create_event(dev)
                            if ev is not None:
                                ev.record(Worker.torch_platform.current_stream(dev))
                                new_events.append(ev)
                            else:
                                Worker.torch_platform.current_stream(dev).synchronize()
                        if new_events:
                            prev_pinned = cur_pinned
                            prev_pinned_events = new_events
                        cur_pinned = []
                else:
                    model.load_state_dict(cur_bucket, strict=False)
            else:
                for key, value in cur_bucket.items():
                    cpu_buffer[key] = value.to("cpu")

        exc_raised = False
        try:
            _consume_bucket(bucket)
            if need_record:
                current_stream = Worker.torch_platform.current_stream(
                    self.bucket_device
                )
                fallback_keepalive.extend(tensors_record_stream(bucket.values()))
            del bucket

            for _ in range(total_buckets - 1):
                bucket = await recv()
                _consume_bucket(bucket)
                if need_record:
                    fallback_keepalive.extend(tensors_record_stream(bucket.values()))
                del bucket

            if not self.load_instant:
                model.load_state_dict(cpu_buffer, strict=False)
                del cpu_buffer
        except BaseException:
            exc_raised = True
            raise
        finally:
            # Synchronize async H2D/D2D copies before dropping any keepalive
            # buffers so mid-sync failures cannot free pinned host memory in use.
            if fallback_keepalive and current_stream is not None:
                if exc_raised:
                    with contextlib.suppress(Exception):
                        current_stream.synchronize()
                else:
                    current_stream.synchronize()
                fallback_keepalive.clear()
            if async_sync_devices:
                for dev in async_sync_devices:
                    if exc_raised:
                        with contextlib.suppress(Exception):
                            Worker.torch_platform.current_stream(dev).synchronize()
                    else:
                        Worker.torch_platform.current_stream(dev).synchronize()
            prev_pinned_events.clear()
            prev_pinned.clear()
            cur_pinned.clear()

        self._last_policy_step = policy_step
        return applied_version
