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

import json

import hydra
import torch.multiprocessing as mp
from omegaconf import open_dict
from omegaconf.omegaconf import OmegaConf

from rlinf.config import validate_cfg
from rlinf.runners.embodied_runner import EmbodiedRunner
from rlinf.scheduler import Cluster
from rlinf.utils.placement import HybridComponentPlacement
from rlinf.workers.env.env_worker import EnvWorker
from rlinf.workers.reward import EmbodiedAPIRewardWorker, EmbodiedRewardWorker

mp.set_start_method("spawn", force=True)

_REWARD_SERVER_COMPONENT_NAME = "reward_server"


@hydra.main(
    version_base="1.1", config_path="config", config_name="maniskill_ppo_openvlaoft"
)
def main(cfg) -> None:
    cfg = validate_cfg(cfg)
    print(json.dumps(OmegaConf.to_container(cfg, resolve=True), indent=2))

    cluster = Cluster(
        cluster_cfg=cfg.cluster, distributed_log_dir=cfg.runner.per_worker_log_path
    )
    component_placement = HybridComponentPlacement(cfg, cluster)
    sglang_server_placement = None
    if cfg.rollout.get("rollout_backend", "huggingface") == "sglang" and bool(
        cfg.rollout.sglang.get("apply_rlinf_patch", False)
    ):
        from rlinf.workers.rollout.sglang.ipc_placement import (
            configure_collocated_sglang,
        )

        # Stamp actor world and engine node count before any worker copies cfg.
        sglang_server_placement = configure_collocated_sglang(
            cfg, cluster, component_placement
        )

    # Create actor worker group
    actor_placement = component_placement.get_strategy("actor")
    use_training_pipeline = bool(cfg.runner.get("use_training_pipeline", False))

    if cfg.algorithm.loss_type == "embodied_sac":
        if use_training_pipeline:
            raise ValueError(
                "runner.use_training_pipeline=True is not supported for embodied_sac."
            )
        from rlinf.workers.actor.fsdp_sac_policy_worker import EmbodiedSACFSDPPolicy

        actor_worker_cls = EmbodiedSACFSDPPolicy
    elif cfg.algorithm.loss_type == "rlt_ac":
        if use_training_pipeline:
            raise ValueError(
                "runner.use_training_pipeline=True is not supported for rlt_ac."
            )
        from rlinf.workers.actor.fsdp_rlt_ac_policy_worker import RLTACFSDPPolicy

        actor_worker_cls = RLTACFSDPPolicy
    elif cfg.algorithm.loss_type == "rlt_td3":
        if use_training_pipeline:
            raise ValueError(
                "runner.use_training_pipeline=True is not supported for rlt_td3."
            )
        from rlinf.workers.actor.fsdp_rlt_td3_policy_worker import RLTTD3FSDPPolicy

        actor_worker_cls = RLTTD3FSDPPolicy
    elif cfg.algorithm.loss_type == "prefix_off_policy":
        if use_training_pipeline:
            raise ValueError(
                "runner.use_training_pipeline=True is not supported for "
                "prefix_off_policy."
            )
        from rlinf.workers.actor.fsdp_prefix_off_policy_worker import (
            PrefixOffPolicyFSDPPolicy,
        )

        actor_worker_cls = PrefixOffPolicyFSDPPolicy
    elif cfg.algorithm.loss_type == "embodied_dagger":
        if use_training_pipeline:
            raise ValueError(
                "runner.use_training_pipeline=True is not supported for embodied_dagger."
            )
        from rlinf.workers.actor.fsdp_dagger_policy_worker import (
            EmbodiedDAGGERFSDPPolicy,
        )

        actor_worker_cls = EmbodiedDAGGERFSDPPolicy
    elif cfg.algorithm.loss_type == "embodied_nft":
        if use_training_pipeline:
            raise ValueError(
                "runner.use_training_pipeline=True is not supported for embodied_nft."
            )
        from rlinf.workers.actor.fsdp_nft_policy_worker import EmbodiedNFTFSDPPolicy

        actor_worker_cls = EmbodiedNFTFSDPPolicy
    elif cfg.algorithm.loss_type == "supermimic":
        if use_training_pipeline:
            raise ValueError(
                "runner.use_training_pipeline=True is not supported for supermimic."
            )
        from rlinf.workers.actor.fsdp_supermimic_policy_worker import (
            EmbodiedSuperMimicFSDPPolicy,
        )

        actor_worker_cls = EmbodiedSuperMimicFSDPPolicy
    elif cfg.algorithm.loss_type == "embodied_refl":
        if use_training_pipeline:
            raise ValueError(
                "runner.use_training_pipeline=True is not supported for embodied_refl."
            )
        from rlinf.workers.actor.fsdp_refl_policy_worker import (
            EmbodiedReFLFSDPPolicy,
        )

        actor_worker_cls = EmbodiedReFLFSDPPolicy
    elif cfg.algorithm.loss_type == "embodied_art":
        if use_training_pipeline:
            raise ValueError(
                "runner.use_training_pipeline=True is not supported for embodied_art."
            )
        from rlinf.workers.actor.fsdp_art_policy_worker import EmbodiedARTFSDPPolicy

        actor_worker_cls = EmbodiedARTFSDPPolicy
    else:
        if use_training_pipeline:
            from rlinf.workers.actor.fsdp_actor_worker_pipeline import (
                PipelineEmbodiedFSDPActor,
            )

            actor_worker_cls = PipelineEmbodiedFSDPActor
        else:
            from rlinf.workers.actor.embodied_fsdp_actor_worker import EmbodiedFSDPActor

            actor_worker_cls = EmbodiedFSDPActor

    actor_group = actor_worker_cls.create_group(cfg).launch(
        cluster, name=cfg.actor.group_name, placement_strategy=actor_placement
    )

    runner_cls = EmbodiedRunner
    if cfg.algorithm.loss_type == "embodied_refl":
        from rlinf.runners.refl_runner import ReFLRunner

        runner_cls = ReFLRunner
    elif cfg.algorithm.loss_type == "supermimic":
        from rlinf.runners.supermimic_runner import SuperMimicRunner

        runner_cls = SuperMimicRunner

    # Create rollout worker group
    rollout_placement = component_placement.get_strategy("rollout")
    rollout_backend = cfg.rollout.get("rollout_backend", "huggingface")
    sglang_server_group = None
    sglang_router_group = None
    if rollout_backend == "phyai":
        from rlinf.workers.rollout.phyai import PhyAIRolloutWorker

        rollout_worker_cls = PhyAIRolloutWorker
    elif rollout_backend == "huggingface" and cfg.algorithm.loss_type == "supermimic":
        from rlinf.workers.rollout.hf.supermimic_rollout_worker import (
            SuperMimicRolloutWorker,
        )

        rollout_worker_cls = SuperMimicRolloutWorker
    elif rollout_backend == "huggingface":
        from rlinf.workers.rollout.hf.huggingface_worker import (
            MultiStepRolloutWorker,
        )

        rollout_worker_cls = MultiStepRolloutWorker
    elif rollout_backend == "sglang":
        from rlinf.workers.rollout.sglang.launcher import (
            launch_sglang_router_and_server,
        )
        from rlinf.workers.rollout.sglang.sglang_embodied_worker import (
            SGLangEmbodiedWorker,
        )

        rollout_worker_cls = SGLangEmbodiedWorker
    else:
        raise ValueError(
            "Expected rollout.rollout_backend 'huggingface', 'phyai', or "
            f"'sglang' for embodied training, got {rollout_backend!r}."
        )
    if rollout_backend == "sglang":
        rollout_group = rollout_worker_cls.create_group(
            cfg, component_placement
        ).launch(
            cluster,
            name=cfg.rollout.group_name,
            placement_strategy=rollout_placement,
        )
        sglang_cfg = cfg.rollout.sglang
        sglang_server_group, sglang_router_group = launch_sglang_router_and_server(
            config=cfg,
            cluster=cluster,
            rollout_hardware_ranks=component_placement.get_hardware_ranks("actor"),
            router_server_args=sglang_cfg,
            placement_strategy=sglang_server_placement,
        )
        server_urls = [
            url for url in sglang_server_group.get_server_url().wait() if url
        ]
        rollout_group.set_sglang_server_urls(server_urls).wait()
        if bool(sglang_cfg.get("apply_rlinf_patch", False)):
            sglang_server_group.init_rlinf_weight_sync().wait()
    else:
        rollout_group = rollout_worker_cls.create_group(cfg).launch(
            cluster,
            name=cfg.rollout.group_name,
            placement_strategy=rollout_placement,
        )

    # Create env worker group
    env_placement = component_placement.get_strategy("env")
    env_worker_cls = EnvWorker
    if cfg.algorithm.loss_type == "supermimic":
        from rlinf.workers.env.supermimic_env_worker import SuperMimicEnvWorker

        env_worker_cls = SuperMimicEnvWorker
    env_group = env_worker_cls.create_group(cfg).launch(
        cluster, name=cfg.env.group_name, placement_strategy=env_placement
    )

    # Create reward worker group
    server_group = None
    router_group = None
    reward_group = None
    reward_cfg = cfg.get("reward", {})
    api_base = str(reward_cfg.get("api", {}).get("api_base") or "").strip()
    if (
        reward_cfg.get("use_reward_model", False)
        and str(reward_cfg.get("worker_type", "model")).lower() == "api"
        and not api_base
    ):
        from rlinf.workers.rollout.sglang import launch_sglang_api

        api_base, server_group, router_group = launch_sglang_api(
            config=cfg,
            cluster=cluster,
            rollout_hardware_ranks=None,
            router_server_args=cfg.router_server_args,
            placement_strategy=component_placement.get_strategy(
                _REWARD_SERVER_COMPONENT_NAME
            ),
        )
        with open_dict(cfg.reward):
            if "api" not in cfg.reward:
                cfg.reward.api = {}
            cfg.reward.api.api_base = api_base

    if reward_cfg.get("use_reward_model", False) and not reward_cfg.get(
        "standalone_realworld", False
    ):
        reward_placement = component_placement.get_strategy("reward")
        reward_worker_cls = (
            EmbodiedAPIRewardWorker
            if str(cfg.reward.get("worker_type", "model")).lower() == "api"
            else EmbodiedRewardWorker
        )
        reward_group = reward_worker_cls.create_group(cfg).launch(
            cluster,
            name=cfg.reward.group_name,
            placement_strategy=reward_placement,
        )

    runner = runner_cls(
        cfg=cfg,
        actor=actor_group,
        rollout=rollout_group,
        env=env_group,
        reward=reward_group,
    )

    runner.init_workers()
    runner.run()

    if reward_group is not None:
        reward_group.stop().wait()
    if router_group is not None:
        router_group.stop().wait()
    if server_group is not None:
        server_group.stop().wait()
    if sglang_router_group is not None:
        sglang_router_group.stop().wait()
    if sglang_server_group is not None:
        sglang_server_group.stop().wait()


if __name__ == "__main__":
    main()
