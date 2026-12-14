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

from omegaconf import DictConfig

from rlinf.scheduler.worker.worker import Worker

_NON_PIPELINE_EMBODIED_LOSS_TYPES = frozenset(
    {
        "embodied_sac",
        "rlt_ac",
        "rlt_td3",
        "prefix_off_policy",
        "embodied_dagger",
        "embodied_nft",
        "embodied_art",
        "supermimic",
        "embodied_refl",
    }
)


def get_actor_worker(cfg: DictConfig) -> type[Worker]:
    """Select the actor worker class for the configured task, backend, and loss."""
    training_backend = cfg.actor.training_backend
    if training_backend == "megatron":
        from rlinf.workers.actor.megatron_actor_worker import MegatronActor

        return MegatronActor

    if training_backend != "fsdp":
        raise ValueError(f"Unsupported training backend: {training_backend}")

    task_type = cfg.runner.get("task_type", None)
    if task_type in (None, "reasoning", "coding_online_rl"):
        from rlinf.workers.actor.fsdp_actor_worker import FSDPActor

        return FSDPActor
    if task_type != "embodied":
        raise ValueError(
            "get_actor_worker supports synchronous 'embodied', 'reasoning', "
            f"and 'coding_online_rl' tasks, got runner.task_type={task_type!r}."
        )

    if (
        cfg.algorithm.get("staleness_threshold", None) is not None
        or cfg.algorithm.get("behave_weight_threshold", None) is not None
    ):
        raise ValueError(
            "Asynchronous embodied configs require examples/embodiment/train_async.py; "
            "get_actor_worker selects synchronous actor workers only."
        )

    loss_type = cfg.algorithm.loss_type
    use_training_pipeline = bool(cfg.runner.get("use_training_pipeline", False))
    if use_training_pipeline and loss_type in _NON_PIPELINE_EMBODIED_LOSS_TYPES:
        raise ValueError(
            f"runner.use_training_pipeline=True is not supported for {loss_type}."
        )

    if loss_type == "embodied_nft":
        from rlinf.workers.actor.fsdp_nft_policy_worker import EmbodiedNFTFSDPPolicy

        return EmbodiedNFTFSDPPolicy
    elif loss_type == "embodied_art":
        from rlinf.workers.actor.fsdp_art_policy_worker import EmbodiedARTFSDPPolicy

        return EmbodiedARTFSDPPolicy
    elif loss_type == "embodied_sac":
        from rlinf.workers.actor.fsdp_sac_policy_worker import EmbodiedSACFSDPPolicy

        return EmbodiedSACFSDPPolicy
    elif loss_type == "rlt_ac":
        from rlinf.workers.actor.fsdp_rlt_ac_policy_worker import RLTACFSDPPolicy

        return RLTACFSDPPolicy
    elif loss_type == "rlt_td3":
        from rlinf.workers.actor.fsdp_rlt_td3_policy_worker import RLTTD3FSDPPolicy

        return RLTTD3FSDPPolicy
    elif loss_type == "prefix_off_policy":
        from rlinf.workers.actor.fsdp_prefix_off_policy_worker import (
            PrefixOffPolicyFSDPPolicy,
        )

        return PrefixOffPolicyFSDPPolicy
    elif loss_type == "embodied_dagger":
        from rlinf.workers.actor.fsdp_dagger_policy_worker import (
            EmbodiedDAGGERFSDPPolicy,
        )

        return EmbodiedDAGGERFSDPPolicy
    elif loss_type == "supermimic":
        from rlinf.workers.actor.fsdp_supermimic_policy_worker import (
            EmbodiedSuperMimicFSDPPolicy,
        )

        return EmbodiedSuperMimicFSDPPolicy
    elif loss_type == "embodied_refl":
        from rlinf.workers.actor.fsdp_refl_policy_worker import (
            EmbodiedReFLFSDPPolicy,
        )

        return EmbodiedReFLFSDPPolicy
    else:
        if not bool(cfg.runner.get("only_eval", False)):
            import rlinf.algorithms.losses  # noqa: F401
            from rlinf.algorithms.registry import LOSS_REGISTRY
            from rlinf.config import load_user_extension_module

            load_user_extension_module()
            if not isinstance(loss_type, str) or loss_type.lower() not in LOSS_REGISTRY:
                raise ValueError(
                    f"Unsupported synchronous embodied algorithm.loss_type={loss_type!r}."
                )
        if use_training_pipeline:
            from rlinf.workers.actor.fsdp_actor_worker_pipeline import (
                PipelineEmbodiedFSDPActor,
            )

            return PipelineEmbodiedFSDPActor
        from rlinf.workers.actor.embodied_fsdp_actor_worker import EmbodiedFSDPActor

        return EmbodiedFSDPActor
