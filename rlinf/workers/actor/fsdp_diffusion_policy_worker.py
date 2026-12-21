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

"""Shared FSDP actor base for velocity-regression diffusion RL workers."""

from __future__ import annotations

from typing import Any

import torch
from omegaconf import OmegaConf

from rlinf.hybrid_engines.fsdp import mixed_precision as fsdp_mp
from rlinf.models.embodiment.base_policy import ForwardType
from rlinf.utils.nested_dict_process import put_tensor_device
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


_CONDITION_INPUT_EXCLUDED_KEYS = frozenset(
    {
        "chains",
        "denoise_inds",
        "action",
        "model_action",
        "nft_x0",
        "nft_xcur",
        "nft_v",
        "nft_xnext",
        "nft_step_index",
        "nft_noise_level",
    }
)


def index_nested_batch(value: Any, indices: torch.Tensor | slice) -> Any:
    """Select leading batch rows from a nested dict of tensors."""
    if isinstance(value, torch.Tensor):
        if isinstance(indices, slice):
            return value[indices]
        return value.index_select(0, indices.to(value.device))
    if isinstance(value, dict):
        return {
            key: index_nested_batch(nested_value, indices)
            for key, nested_value in value.items()
        }
    return value


class EmbodiedDiffusionFSDPPolicy(EmbodiedFSDPActor):
    """Shared FSDP primitives for diffusion/flow velocity RL policies."""

    _cached_ref_model: torch.nn.Module | None = None

    def run_training(self) -> dict[str, float]:
        """Subclasses implement the algorithm-specific diffusion training loop."""
        raise NotImplementedError(
            f"{self.__class__.__name__} is a base class for velocity-based "
            "diffusion RL workers; use EmbodiedNFTFSDPPolicy or "
            "EmbodiedARTFSDPPolicy."
        )

    def _ensure_training_state_loaded(self) -> None:
        if self.is_weight_offloaded:
            self.load_param_and_grad(self.device)
        if self.is_optimizer_offloaded:
            self.load_optimizer(self.device)

    def _filter_condition_inputs(
        self,
        forward_inputs: dict[str, Any],
        indices: torch.Tensor | slice | None = None,
    ) -> dict[str, Any]:
        """Strip rollout and diffusion bookkeeping keys, keeping model condition inputs.

        Preserves model-specific condition tensors such as Cosmos3's
        ``nft_joint_x0`` and ``nft_joint_noise``. Subclasses may override this
        method to narrow condition inputs further.
        """
        inputs = {
            key: value
            for key, value in forward_inputs.items()
            if not key.startswith("art_") and key not in _CONDITION_INPUT_EXCLUDED_KEYS
        }
        return inputs if indices is None else index_nested_batch(inputs, indices)

    def _velocity_call_kwargs(
        self,
        forward_inputs: dict[str, Any],
        x_t: torch.Tensor,
        timesteps: torch.Tensor,
        *,
        env_name: str | None = None,
        **velocity_kwargs: Any,
    ) -> dict[str, Any]:
        call_kwargs: dict[str, Any] = {
            "forward_type": ForwardType.VELOCITY,
            "forward_inputs": forward_inputs,
            "velocity_inputs": {"x_t": x_t, "timesteps": timesteps},
            "compute_values": False,
        }
        if env_name is not None:
            call_kwargs["env_name"] = env_name
        call_kwargs.update(velocity_kwargs)
        return call_kwargs

    def forward_velocity(
        self,
        forward_inputs: dict[str, Any],
        x_t: torch.Tensor,
        timesteps: torch.Tensor,
        *,
        env_name: str | None = None,
        **velocity_kwargs: Any,
    ) -> torch.Tensor:
        """Predict differentiable actor velocities at ``(x_t, timesteps)``."""
        call_kwargs = self._velocity_call_kwargs(
            forward_inputs,
            x_t,
            timesteps,
            env_name=env_name,
            **velocity_kwargs,
        )
        with self.amp_context:
            output = self.model(**call_kwargs)
        return output["v_theta"]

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
        """Evaluate frozen velocities in eval mode under ``self.amp_context``.

        Uses the online actor model when ``reference_state_dict`` is ``None``;
        otherwise loads ``reference_state_dict`` into a cached non-FSDP
        reference model while offloading the online actor weights. Always
        restores model training mode and weight residency on exit.

        Supports both single-step inputs (``timesteps`` of shape ``[N]``) and
        multi-timestep trajectories (``timesteps`` of shape ``[N, T]``). Model-
        specific options (such as OpenPI's ``executed_only`` or
        ``compute_values``) pass through via ``**velocity_kwargs``.

        When ``reference_state_dict`` is ``None`` under FSDP, every rank must
        execute the same number of micro-batches and timesteps to keep FSDP
        collectives aligned.
        """
        micro_bs = int(self.cfg.actor.micro_batch_size)
        row_count = states.shape[0]
        multi_step = timesteps.ndim == 2
        use_reference = reference_state_dict is not None
        training_was_on_device = False
        was_training = self.model.training
        filtered_inputs = self._filter_condition_inputs(condition_inputs)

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

            states_seq = states if multi_step else states.unsqueeze(1)
            timesteps_seq = timesteps if multi_step else timesteps.unsqueeze(1)
            timestep_count = timesteps_seq.shape[1]
            if row_count == 0 or timestep_count == 0:
                empty_shape = (
                    (row_count, timestep_count, *states.shape[2:])
                    if multi_step
                    else (0, *states.shape[1:])
                )
                return states.new_empty(empty_shape)

            chunks: list[torch.Tensor] = []
            for start in range(0, row_count, micro_bs):
                rows = slice(start, min(start + micro_bs, row_count))
                fi_slice = put_tensor_device(
                    index_nested_batch(filtered_inputs, rows), self.device
                )
                step_chunks: list[torch.Tensor] = []
                for timestep_index in range(timestep_count):
                    call_kwargs = self._velocity_call_kwargs(
                        fi_slice,
                        states_seq[rows, timestep_index].to(self.device),
                        timesteps_seq[rows, timestep_index].to(self.device),
                        env_name=env_name,
                        **velocity_kwargs,
                    )
                    with self.amp_context:
                        out = active_model(**call_kwargs)
                    step_chunks.append(out["v_theta"].detach().cpu())
                chunks.append(torch.stack(step_chunks, dim=1))
            replayed = torch.cat(chunks, dim=0).to(states.device)
            return replayed if multi_step else replayed.squeeze(1)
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
