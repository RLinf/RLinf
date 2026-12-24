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

from abc import ABC, abstractmethod
from enum import Enum
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

    from rlinf.data.schema.embodied_types import Trajectory


class ForwardType(Enum):
    DEFAULT = "default"
    SFT = "sft"
    CFG = "cfg"
    SAC = "sac"
    SAC_Q = "sac_q"
    CROSSQ = "crossq"
    CROSSQ_Q = "crossq_q"
    IQL_ACTOR = "iql_actor"
    IQL_CRITIC = "iql_critic"
    IQL_VALUE = "iql_value"
    NFT = "nft"
    ART = "art"
    SUPERMIMIC_WORLD_MODEL = "supermimic_world_model"
    SUPERMIMIC_ACTOR = "supermimic_actor"
    SUPERMIMIC_CRITIC = "supermimic_critic"
    REFL = "refl"


class BasePolicy(ABC):
    """
    Base interface for all policies.

    Subclasses must implement:
        - forward
        - default_forward
        - predict_action_batch

    Optional overrides:
        - sft_forward
        - refl_forward
        - sac_forward
        - sac_q_forward
        - prepare_sac_trajectories
        - prepare_sac_batch
        - sac_query_reward
        - select_sac_target_parameter
        - after_sac_actor_update
        - crossq_forward
        - crossq_q_forward
        - iql_forward
        - predict_value_batch
        - prepare_dagger_sft_batch
        - prepare_for_inference
        - prepare_nft_reference_model

    Per-env I/O for heterogeneous runs:
        Models that configure per-env I/O under ``model.envs.<name>`` register a
        ``validate_env_cfg`` hook in :func:`rlinf.models.register_model` and
        accept ``env_name: str | None = None`` in ``predict_action_batch`` and
        their forward methods. Rollout and actor workers isolate batches per
        configured env and pass ``env_name`` automatically.
    """

    def forward(self, forward_type=ForwardType.DEFAULT, **kwargs):
        if forward_type == ForwardType.DEFAULT:
            return self.default_forward(**kwargs)
        elif forward_type == ForwardType.REFL:
            return self.refl_forward(**kwargs)
        else:
            raise NotImplementedError

    def refl_forward(
        self,
        forward_inputs: dict[str, Any],
        xt_source: str = "rollout",
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Return differentiable ``samples`` for a ReFL scorer.

        The model owns time units, state selection, noising, and sample decoding.

        Args:
            forward_inputs: Model-specific sampling conditions or explicit training inputs.
            xt_source: Select a trajectory state or a model-specific resample.
            **kwargs: Additional model-specific generation inputs.

        Returns:
            A dict containing ``samples``, with gradients to trainable policy
            parameters and the layout expected by the configured scorer. Models
            may also return ``forward_inputs`` with prepared scorer context;
            otherwise the scorer receives the original inputs.
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} does not support ReFL sample generation."
        )

    def sac_forward(self, **kwargs):
        raise NotImplementedError

    def sac_q_forward(self, **kwargs):
        raise NotImplementedError

    def prepare_sac_trajectories(
        self, trajectories: list[Trajectory]
    ) -> list[Trajectory]:
        """Prepare collected trajectories before replay insertion.

        The model may be offloaded; overrides operate on input data without
        accessing model tensors or running a forward pass.

        Args:
            trajectories: Rollouts received by the synchronous SAC worker.

        Returns:
            Trajectories to insert into replay; unchanged by default.
        """
        return trajectories

    def prepare_sac_batch(self, batch: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        """Prepare one device-resident microbatch before all SAC forward passes.

        Args:
            batch: Replay microbatch. Overrides may modify it in place without
                accessing model parameters or running a forward pass.

        Returns:
            The prepared batch and whether model augmentation replaces generic
            DRQ. The default returns the input and False without consuming RNG.
        """
        return batch, False

    def sac_query_reward(
        self, rewards: torch.Tensor, terminations: torch.Tensor
    ) -> torch.Tensor:
        """Reduce substep rewards to the one-step SAC backup for a query."""
        return rewards.sum(dim=-1, keepdim=True)

    def select_sac_target_parameter(self, name: str) -> bool | None:
        """Select a wrapped parameter for a model-specific target update.

        Args:
            name: Parameter name from the wrapped online model.

        Returns:
            True for direct EMA, False to skip, or None to use the worker's
            existing target-update rules. The default is None.
        """
        return None

    def after_sac_actor_update(self) -> None:
        """Update model bookkeeping after a completed SAC actor/alpha phase.

        Called once per rank when the actor is updated. Overrides may update
        persistent counters, but must not run forwards or modify parameters.
        The default leaves model state unchanged.
        """

    def crossq_forward(self, **kwargs):
        raise NotImplementedError

    def crossq_q_forward(self, **kwargs):
        raise NotImplementedError

    def iql_forward(self, **kwargs):
        raise NotImplementedError

    def prepare_dagger_sft_batch(self, batch):
        raise NotImplementedError(
            f"{self.__class__.__name__} does not support DAgger SFT training."
        )

    def on_optimizer_step(self, step: int, *, restored: bool = False) -> None:
        """Advance model state after an optimizer update, or restore its step on resume."""

    def prepare_for_inference(self, device: Any) -> None:
        """Prepare the policy instance on ``device`` before rollout inference."""
        del device

    def prepare_nft_reference_model(self) -> None:
        """Release state unused by NFT forward on a cached reference model."""

    @abstractmethod
    def default_forward(self, **kwargs): ...

    @abstractmethod
    def predict_action_batch(self, **kwargs): ...

    def supports_value_only_bootstrap(self) -> bool:
        """Return whether this policy instance can run ``predict_value_batch``."""
        return type(self).predict_value_batch is not BasePolicy.predict_value_batch

    def predict_value_batch(self, env_obs):
        raise NotImplementedError(
            f"{self.__class__.__name__} does not support value-only bootstrap; "
            "set rollout.value_only_bootstrap=False."
        )

    def enable_torch_compile(
        self,
        mode: str = "max-autotune-no-cudagraphs",
    ):
        raise NotImplementedError(
            "torch compile is not supported for current policy, please set `enable_torch_compile=False` for now"
        )

    def capture_cuda_graph(self, train_batch_size: int, eval_batch_size: int):
        raise NotImplementedError(
            "cuda graph is not supported for current policy, please set `enable_cuda_graph=False` for now"
        )

    def release_cuda_graph(self):
        from rlinf.utils.cuda_graph import CUDAGraphManager

        if self.is_cuda_graph_enabled():
            self.cuda_graph_manager: CUDAGraphManager
            self.cuda_graph_manager.destroy()
            self.cuda_graph_manager = None

    def is_cuda_graph_enabled(self) -> bool:
        return (
            hasattr(self, "cuda_graph_manager") and self.cuda_graph_manager is not None
        )
