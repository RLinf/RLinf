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

from contextlib import nullcontext
from typing import Any

import torch

from rlinf.models.embodiment.base_policy import ForwardType
from rlinf.utils.nested_dict_process import put_tensor_device
from rlinf.utils.pinned_offload import pinned_offload_context
from rlinf.utils.utils import clear_memory
from rlinf.workers.actor.embodied_fsdp_actor_worker import EmbodiedFSDPActor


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

    def _velocity_call_kwargs(
        self,
        forward_inputs: dict[str, Any],
        x_t: torch.Tensor,
        timesteps: torch.Tensor,
        *,
        executed_only: bool = False,
        env_name: str | None = None,
    ) -> dict[str, Any]:
        call_kwargs: dict[str, Any] = {
            "forward_type": ForwardType.VELOCITY,
            "forward_inputs": forward_inputs,
            "velocity_inputs": {"x_t": x_t, "timesteps": timesteps},
            "compute_values": False,
        }
        if executed_only:
            call_kwargs["executed_only"] = True
        if env_name is not None:
            call_kwargs["env_name"] = env_name
        return call_kwargs

    def forward_velocity(
        self,
        forward_inputs: dict[str, Any],
        x_t: torch.Tensor,
        timesteps: torch.Tensor,
        *,
        executed_only: bool = False,
        env_name: str | None = None,
    ) -> torch.Tensor:
        """Predict differentiable actor velocities at ``(x_t, timesteps)``."""
        call_kwargs = self._velocity_call_kwargs(
            forward_inputs,
            x_t,
            timesteps,
            executed_only=executed_only,
            env_name=env_name,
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
        use_reference: bool = False,
        executed_only: bool = False,
        env_name: str | None = None,
    ) -> torch.Tensor:
        """Evaluate frozen velocities across micro-batches on the online or ref model.

        Supports both single-step inputs (``timesteps`` of shape ``[N]``) and
        multi-timestep trajectories (``timesteps`` of shape ``[N, T]``).
        """
        micro_bs = int(self.cfg.actor.micro_batch_size)
        row_count = states.shape[0]
        multi_step = timesteps.ndim == 2
        training_was_on_device = False
        was_training = self.model.training

        if use_reference:
            training_was_on_device = not self.is_weight_offloaded
            if training_was_on_device:
                self.offload_param_and_grad()
                clear_memory()
            if self._cached_ref_model is None:
                ref_model = self.model_provider_func()
                ref_model.eval()
                ref_model.requires_grad_(False)
                ref_model.prepare_reference_model()
                self._cached_ref_model = ref_model
            else:
                ref_model = self._cached_ref_model
            ref_model.load_state_dict(self.get_rollout_state_dict(), strict=False)
            ref_model.to(self.device)
            active_model = ref_model
            run_ctx = nullcontext()
        else:
            self.model.eval()
            active_model = self.model
            run_ctx = self.amp_context

        try:
            if multi_step:
                timestep_count = timesteps.shape[1]
                replayed = torch.empty_like(states)
                for start in range(0, row_count, micro_bs):
                    rows = slice(start, min(start + micro_bs, row_count))
                    fi_slice = put_tensor_device(
                        index_nested_batch(condition_inputs, rows), self.device
                    )
                    for timestep_index in range(timestep_count):
                        call_kwargs = self._velocity_call_kwargs(
                            fi_slice,
                            states[rows, timestep_index].to(self.device),
                            timesteps[rows, timestep_index].to(self.device),
                            executed_only=executed_only,
                            env_name=env_name,
                        )
                        with run_ctx:
                            out = active_model(**call_kwargs)
                        replayed[rows, timestep_index] = out["v_theta"].detach().to(
                            replayed.device
                        )
            else:
                chunks: list[torch.Tensor] = []
                for start in range(0, row_count, micro_bs):
                    rows = slice(start, min(start + micro_bs, row_count))
                    fi_slice = put_tensor_device(
                        index_nested_batch(condition_inputs, rows), self.device
                    )
                    call_kwargs = self._velocity_call_kwargs(
                        fi_slice,
                        states[rows].to(self.device),
                        timesteps[rows].to(self.device),
                        executed_only=executed_only,
                        env_name=env_name,
                    )
                    with run_ctx:
                        out = active_model(**call_kwargs)
                    chunks.append(out["v_theta"].detach().cpu())
                replayed = torch.cat(chunks, dim=0).to(states.device)
        finally:
            if use_reference:
                with pinned_offload_context():
                    self._cached_ref_model.to("cpu")
                clear_memory()
                if training_was_on_device:
                    self.load_param_and_grad(self.device)
            else:
                self.model.train(was_training)
                self.torch_platform.empty_cache()

        return replayed
