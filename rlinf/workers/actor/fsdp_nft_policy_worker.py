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

"""FSDP actor worker for Diffusion-NFT."""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

from rlinf.algorithms.diffusion.nft import (
    build_nft_schedule,
    compute_nft_loss,
    get_nft_tau,
    init_nft_ema_state,
    nft_requires_ema,
    resample_nft_inputs,
    update_nft_ema,
)
from rlinf.algorithms.diffusion.velocity import (
    filter_velocity_condition_inputs,
    forward_velocity,
)
from rlinf.algorithms.diffusion.velocity import (
    replay_velocities as replay_model_velocities,
)
from rlinf.hybrid_engines.fsdp import mixed_precision as fsdp_mp
from rlinf.scheduler.worker.worker import Worker
from rlinf.utils.distributed import all_reduce_dict
from rlinf.utils.metric_utils import append_to_dict
from rlinf.utils.nested_dict_process import put_tensor_device, split_dict_to_chunk
from rlinf.utils.pinned_offload import pinned_offload_context
from rlinf.utils.precision import torch_dtype_from_precision
from rlinf.utils.utils import clear_memory
from rlinf.workers.actor.embodied_fsdp_actor_worker import EmbodiedFSDPActor


def _should_apply_ref_mixed_precision(actor_cfg: Any) -> bool:
    """Return whether the unsharded reference model should mirror FSDP1 mixed precision."""
    fsdp_cfg = actor_cfg.get("fsdp_config")
    if not fsdp_cfg:
        return False
    if fsdp_mp.normalize_fsdp_strategy(fsdp_cfg) != "fsdp":
        return False
    if OmegaConf.select(fsdp_cfg, "amp_autocast.enabled", default=False):
        return False
    mp_cfg = fsdp_cfg.get("mixed_precision") or {}
    if fsdp_mp.has_root_forward_input_cast(mp_cfg):
        return False
    has_rules = bool(fsdp_cfg.get("mixed_precision_rules") or {})
    root_param_dtype = torch_dtype_from_precision(mp_cfg.get("param_dtype", None))
    root_buffer_dtype = torch_dtype_from_precision(mp_cfg.get("buffer_dtype", None))
    return has_rules or root_param_dtype is not None or root_buffer_dtype is not None


class _RolloutEMA:
    """Replicated EMA weight cache used as NFT's lagged rollout/reference policy."""

    def __init__(
        self,
        tau_cfg: Any,
        *,
        use_fp32: bool = False,
        filename: str = "nft_rollout_state.pt",
    ) -> None:
        self.tau_cfg = tau_cfg
        self.use_fp32 = bool(use_fp32)
        self.filename = filename
        self.state_dict: dict[str, Any] = {}
        self._dtypes: dict[str, torch.dtype] = {}

    def initialize(
        self,
        full_state_dict: dict[str, Any],
        param_names_need_sync: list[str],
    ) -> None:
        """Clone initial EMA weights from the actor's full state dict."""
        self._dtypes = {
            key: value.dtype
            for key, value in full_state_dict.items()
            if torch.is_tensor(value)
        }
        self.state_dict = init_nft_ema_state(
            full_state_dict,
            param_names_need_sync,
            use_fp32=self.use_fp32,
        )

    def active(self, version: int) -> bool:
        """Return whether the lagged EMA policy is active at ``version``."""
        return bool(self.state_dict) and get_nft_tau(self.tau_cfg, version) < 1.0

    def update(self, current_state: dict[str, Any], version: int) -> None:
        """Blend ``current_state`` into the EMA cache using the scheduled rate."""
        if not self.state_dict:
            return
        update_nft_ema(
            self.state_dict, current_state, get_nft_tau(self.tau_cfg, version)
        )

    def offload(self) -> None:
        """Move cached EMA tensors to pinned CPU memory."""
        if not self.state_dict:
            return
        with pinned_offload_context():
            for key, value in self.state_dict.items():
                if torch.is_tensor(value) and value.device.type != "cpu":
                    self.state_dict[key] = value.to("cpu")

    def load(self, device_id: int | str | torch.device) -> None:
        """Move cached EMA tensors from CPU back to ``device_id``."""
        if not self.state_dict:
            return
        if isinstance(device_id, torch.device):
            device = device_id
        elif isinstance(device_id, int):
            device_type = Worker.torch_device_type
            device = (
                torch.device("cpu")
                if device_type in (None, "cpu")
                else torch.device(f"{device_type}:{device_id}")
            )
        else:
            device = torch.device(device_id)
        for key, value in self.state_dict.items():
            if torch.is_tensor(value) and value.device.type == "cpu":
                self.state_dict[key] = value.to(device)

    def save(self, save_path: str, rank: int) -> None:
        """Atomically save the EMA state dict on rank 0 and propagate errors."""
        if not self.state_dict:
            return
        path = os.path.join(save_path, self.filename)
        status: list[str | None] = [None]
        save_error: Exception | None = None
        if rank == 0:
            try:
                state = {
                    key: value.detach().cpu() if torch.is_tensor(value) else value
                    for key, value in self.state_dict.items()
                }
                torch.save(state, path + ".tmp")
                os.replace(path + ".tmp", path)
            except Exception as error:
                save_error = error
                status[0] = f"Failed to save NFT EMA weights to '{path}': {error}"
        torch.distributed.broadcast_object_list(status, src=0)
        if status[0] is not None:
            raise RuntimeError(status[0]) from save_error

    def load_checkpoint(
        self,
        load_path: str,
        *,
        reinit_fn: Callable[[], None],
        log_warning: Callable[[str], None],
    ) -> None:
        """Restore saved EMA weights or re-initialize from the actor if absent."""
        if not self.state_dict:
            return
        path = os.path.join(load_path, self.filename)
        if not os.path.isfile(path):
            log_warning(
                f"NFT checkpoint '{path}' has no EMA weights; initializing EMA "
                "from the restored actor. This is not an exact training resume."
            )
            reinit_fn()
            return

        state = torch.load(path, map_location="cpu", weights_only=True)
        expected_keys = set(self.state_dict)
        if set(state) != expected_keys:
            raise ValueError(
                "NFT EMA checkpoint keys do not match the actor: "
                f"missing={sorted(expected_keys - set(state))}, "
                f"unexpected={sorted(set(state) - expected_keys)}."
            )
        for key, target in self.state_dict.items():
            value = state[key]
            if torch.is_tensor(target) and (
                not torch.is_tensor(value)
                or value.shape != target.shape
                or value.dtype not in (target.dtype, self._dtypes[key])
            ):
                raise ValueError(
                    f"NFT EMA checkpoint tensor '{key}' expected shape "
                    f"{tuple(target.shape)} and dtype {target.dtype} or "
                    f"{self._dtypes[key]}, found shape {getattr(value, 'shape', None)} "
                    f"and dtype {getattr(value, 'dtype', None)}."
                )
        with torch.no_grad():
            for key, target in self.state_dict.items():
                if torch.is_tensor(target):
                    target.copy_(state[key])
                else:
                    self.state_dict[key] = state[key]


class EmbodiedNFTFSDPPolicy(EmbodiedFSDPActor):
    """FSDP policy worker for Diffusion-NFT with optional lagged rollout EMA."""

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__(cfg)
        self._cached_ref_model: torch.nn.Module | None = None
        tau_cfg = self.cfg.algorithm.get("nft_tau", 1.0)
        self._rollout_ema: _RolloutEMA | None = (
            _RolloutEMA(
                tau_cfg,
                use_fp32=bool(self.cfg.algorithm.get("nft_ema_fp32", False)),
            )
            if nft_requires_ema(tau_cfg)
            else None
        )

    def init_worker(self) -> None:
        """Initialize FSDP actor state and any lagged rollout EMA cache."""
        super().init_worker()
        self._init_rollout_ema()

    def _init_rollout_ema(self) -> None:
        self._cached_ref_model = None
        if self._rollout_ema is None:
            return
        was_offloaded = self.is_weight_offloaded
        if was_offloaded:
            self.load_param_and_grad(self.device)
        try:
            src = self.get_model_state_dict(cpu_offload=False, full_state_dict=True)
            self._rollout_ema.initialize(src, self.param_names_need_sync)
        finally:
            if was_offloaded:
                self.offload_param_and_grad()

    def offload_param_and_grad(self, offload_grad: bool = False) -> None:
        """Offload FSDP parameters and any replicated rollout EMA cache to CPU."""
        super().offload_param_and_grad(offload_grad)
        if self._rollout_ema is not None:
            self._rollout_ema.offload()

    def load_param_and_grad(self, device_id: int, load_grad: bool = False) -> None:
        """Load FSDP parameters and any replicated rollout EMA cache to device."""
        super().load_param_and_grad(device_id, load_grad)
        if self._rollout_ema is not None:
            self._rollout_ema.load(device_id)

    def save_checkpoint(self, save_path: str, step: int = 0) -> None:
        """Save FSDP actor state and any replicated NFT EMA weights."""
        super().save_checkpoint(save_path, step)
        if self._rollout_ema is not None:
            self._rollout_ema.save(save_path, self._rank)

    def load_checkpoint(self, load_path: str) -> None:
        """Restore FSDP actor state and any replicated NFT EMA weights."""
        super().load_checkpoint(load_path)
        if self._rollout_ema is None:
            return
        self._rollout_ema.load_checkpoint(
            load_path,
            reinit_fn=self._init_rollout_ema,
            log_warning=self.log_warning,
        )
        self._cached_ref_model = None

    def _current_tau(self) -> float:
        return get_nft_tau(self.cfg.algorithm.get("nft_tau", 1.0), int(self.version))

    def get_rollout_state_dict(self) -> dict[str, Any]:
        """Return lagged EMA weights when active; otherwise return online actor state."""
        if self._rollout_ema is not None and self._rollout_ema.active(
            int(self.version)
        ):
            return self._rollout_ema.state_dict
        return super().get_rollout_state_dict()

    @torch.no_grad()
    def replay_velocities(
        self,
        condition_inputs: dict[str, Any],
        states: torch.Tensor,
        timesteps: torch.Tensor,
        *,
        reference_state_dict: dict[str, Any] | None = None,
        env_name: str | None = None,
        **velocity_kwargs: Any,
    ) -> torch.Tensor:
        """Evaluate frozen velocities on the online actor or cached reference model.

        Uses the online actor in eval mode when ``reference_state_dict`` is
        ``None``; otherwise offloads online actor weights and evaluates
        ``reference_state_dict`` in a cached non-FSDP reference model. Always
        restores model training mode and weight residency on exit.
        """
        use_reference = reference_state_dict is not None
        training_was_on_device = False
        was_training = self.model.training
        try:
            if use_reference:
                if not self.is_weight_offloaded:
                    self.offload_param_and_grad()
                    training_was_on_device = True
                    clear_memory()
                if self._cached_ref_model is None:
                    ref_model = self.model_provider_func()
                    if _should_apply_ref_mixed_precision(self.cfg.actor):
                        fsdp_mp.apply_mixed_precision(ref_model, self.cfg.actor)
                    ref_model.requires_grad_(False)
                    ref_model.eval()
                    ref_model.prepare_reference_model()
                    self._cached_ref_model = ref_model
                self._cached_ref_model.load_state_dict(
                    reference_state_dict, strict=False
                )
                self._cached_ref_model.to(self.device)
                active_model = self._cached_ref_model
            else:
                self.model.eval()
                active_model = self.model

            return replay_model_velocities(
                active_model,
                condition_inputs,
                states,
                timesteps,
                micro_batch_size=int(self.cfg.actor.micro_batch_size),
                device=self.device,
                amp_context=self.amp_context,
                env_name=env_name,
                **velocity_kwargs,
            )
        finally:
            if use_reference:
                if self._cached_ref_model is not None:
                    with pinned_offload_context():
                        self._cached_ref_model.to("cpu")
                clear_memory()
                if training_was_on_device:
                    self.load_param_and_grad(self.device)
            else:
                self.model.train(was_training)
                self.torch_platform.empty_cache()

    def _precompute_training_inputs(
        self,
        *,
        env_name: str | None,
        reference_state_dict: dict[str, Any] | None,
    ) -> None:
        forward_inputs = self.rollout_batch["forward_inputs"]
        num_steps = self.model.config.num_steps
        recompute_v = bool(self.cfg.algorithm.get("recompute_v", False))

        if self.cfg.algorithm.get("nft_xcur_source", "rollout") == "resample":
            xcur, step_indices = resample_nft_inputs(
                forward_inputs["nft_x0"], num_steps
            )
            forward_inputs["nft_xcur"] = xcur
            forward_inputs["nft_step_index"] = step_indices
            recompute_v = True

        if recompute_v:
            xcur = forward_inputs["nft_xcur"]
            _, timesteps = build_nft_schedule(
                forward_inputs["nft_step_index"],
                xcur.device,
                xcur.dtype,
                num_steps=num_steps,
            )
            forward_inputs["nft_v"] = self.replay_velocities(
                forward_inputs,
                xcur,
                timesteps,
                reference_state_dict=reference_state_dict,
                env_name=env_name,
            )

    @Worker.timer("run_training")
    def run_training(self) -> dict[str, float]:
        """Run Diffusion-NFT velocity updates with optional lagged EMA decay."""
        tau = self._current_tau()
        off_policy_ema = self._rollout_ema is not None and self._rollout_ema.active(
            int(self.version)
        )
        reference_state_dict = self._rollout_ema.state_dict if off_policy_ema else None
        # Off-policy EMA replay loads a separate reference model; defer loading
        # training weights until after replay to avoid a GPU->CPU->GPU round trip.
        if not off_policy_ema:
            self._ensure_training_state_loaded()

        self._order_training_batch()
        assert len(self.rollout_batches) == 1, (
            "NFT training expects every env to share one observation format "
            f"and model I/O pool, got {len(self.rollout_batches)} pools; align "
            "observations with env.train.policy_obs and do not split training "
            "envs across multiple actor.model.envs profiles."
        )
        self.rollout_batch = self.rollout_batches[0]
        assert len(self._pool_env_names) == 1, (
            f"Expected 1 pool env name for NFT training, got {len(self._pool_env_names)}."
        )
        env_name = self._pool_env_names[0]

        with torch.no_grad():
            self._precompute_training_inputs(
                env_name=env_name,
                reference_state_dict=reference_state_dict,
            )

        if off_policy_ema:
            self._ensure_training_state_loaded()

        self.model.train()
        micro_batch_size = int(self.cfg.actor.micro_batch_size)
        assert (
            self.cfg.actor.global_batch_size % (micro_batch_size * self._world_size)
            == 0
        ), "global_batch_size is not divisible by micro_batch_size * world_size"
        self.gradient_accumulation = (
            self.cfg.actor.global_batch_size // micro_batch_size // self._world_size
        )

        rollout_size = self.rollout_batch["advantages"].shape[0]
        batch_size_per_rank = self.cfg.actor.global_batch_size // self._world_size
        assert rollout_size % batch_size_per_rank == 0, (
            f"{rollout_size} is not divisible by {batch_size_per_rank}"
        )

        metrics: dict[str, list[float]] = {}
        update_epoch = int(self.cfg.algorithm.get("update_epoch", 1))
        num_steps = self.model.config.num_steps
        for _ in range(update_epoch):
            global_batches = split_dict_to_chunk(
                self.rollout_batch, rollout_size // batch_size_per_rank
            )
            for global_batch in global_batches:
                micro_batches = split_dict_to_chunk(
                    global_batch, batch_size_per_rank // micro_batch_size
                )
                self.optimizer.zero_grad()
                for idx, batch in enumerate(micro_batches):
                    batch = put_tensor_device(batch, self.device)
                    backward_ctx = self.before_micro_batch(
                        self.model,
                        is_last_micro_batch=(idx + 1) == self.gradient_accumulation,
                    )
                    forward_inputs = batch["forward_inputs"]
                    x_t = forward_inputs["nft_xcur"]
                    schedule, timesteps = build_nft_schedule(
                        forward_inputs["nft_step_index"],
                        x_t.device,
                        x_t.dtype,
                        num_steps=num_steps,
                    )
                    v_theta = forward_velocity(
                        self.model,
                        filter_velocity_condition_inputs(forward_inputs),
                        x_t,
                        timesteps,
                        amp_context=self.amp_context,
                        env_name=env_name,
                    )
                    loss, step_metrics = compute_nft_loss(
                        v_theta,
                        forward_inputs,
                        batch["advantages"],
                        batch["loss_mask"],
                        schedule=schedule,
                        config=self.cfg.algorithm,
                        valid_action_mask=batch.get("valid_action_mask"),
                    )
                    step_metrics["actor/nft_tau"] = tau
                    if self.enable_sft_co_train:
                        loss = self._train_sft_epoch(step_metrics, loss)

                    loss = loss / self.gradient_accumulation
                    with backward_ctx:
                        self.grad_scaler.scale(loss).backward()

                    step_metrics["actor/total_loss"] = loss.detach().item()
                    append_to_dict(metrics, step_metrics)
                    micro_batches[idx] = None
                    del batch, loss, step_metrics

                self.torch_platform.empty_cache()
                grad_norm, lr_list = self.optimizer_step()
                append_to_dict(
                    metrics, self.build_optimizer_step_metrics(grad_norm, lr_list)
                )

        self.lr_scheduler.step()
        if self._rollout_ema is not None:
            current = self.get_model_state_dict(cpu_offload=False, full_state_dict=True)
            self._rollout_ema.update(current, int(self.version))
            del current
        self.optimizer.zero_grad()
        self.rollout_batch = None
        self.rollout_batches = []
        clear_memory()
        mean_metrics = {key: float(np.mean(values)) for key, values in metrics.items()}
        return all_reduce_dict(mean_metrics, op=torch.distributed.ReduceOp.AVG)
