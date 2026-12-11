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

"""Entry script for OSWorld visual desktop async RL training in RLinf."""

import json

import hydra
import torch.multiprocessing as mp
from omegaconf.omegaconf import OmegaConf

from rlinf.agents.osworld import (
    OSWorldAgentLoopWorker,
    OSWorldEnvToolWorker,
    OSWorldTaskDataset,
)
from rlinf.config import validate_cfg
from rlinf.models.tokenization.hf import hf_tokenizer
from rlinf.runners.async_agent_runner import AsyncAgentRunner
from rlinf.scheduler import Cluster, NodePlacementStrategy
from rlinf.utils.placement import ModelParallelComponentPlacement
from rlinf.utils.utils import output_redirector
from rlinf.workers.agent.tool_worker import ToolWorkerInfo
from rlinf.workers.rollout.utils import get_rollout_backend_worker
from rlinf.workers.rollout_buffer.rollout_buffer_worker import RolloutBufferWorker

mp.set_start_method("spawn", force=True)


def get_ma_actor_worker(cfg):
    """Select the multi-agent actor worker based on ``actor.training_backend``."""
    if cfg.actor.training_backend == "fsdp":
        from rlinf.workers.actor.ma_fsdp_actor_worker import MAFSDPActor

        return MAFSDPActor
    if cfg.actor.training_backend == "megatron":
        from rlinf.workers.actor.ma_megatron_actor_worker import MAMegatronActor

        return MAMegatronActor
    raise ValueError(
        f"Unsupported training backend for OSWorld actor: {cfg.actor.training_backend}"
    )


def build_osworld_datasets(cfg, tokenizer):
    """Build train and optional validation :class:`OSWorldTaskDataset` instances."""
    osworld_data = cfg.data.osworld
    train_ds = OSWorldTaskDataset(
        manifest_path=osworld_data.train_manifest_path,
        examples_dir=osworld_data.examples_dir,
        config=cfg,
        tokenizer=tokenizer,
        exclude_proxy=bool(osworld_data.get("exclude_proxy", True)),
        domains=list(osworld_data.domains) if osworld_data.get("domains") else None,
        max_tasks=osworld_data.get("max_train_tasks", None),
    )
    val_ds = None
    val_manifest = osworld_data.get("val_manifest_path", None)
    if val_manifest:
        val_ds = OSWorldTaskDataset(
            manifest_path=val_manifest,
            examples_dir=osworld_data.examples_dir,
            config=cfg,
            tokenizer=tokenizer,
            exclude_proxy=bool(osworld_data.get("exclude_proxy", True)),
            domains=list(osworld_data.domains) if osworld_data.get("domains") else None,
            max_tasks=osworld_data.get("max_val_tasks", None),
        )
    return train_ds, val_ds


@hydra.main(version_base="1.1")
@output_redirector
def main(cfg) -> None:
    cfg = validate_cfg(cfg)
    OSWorldAgentLoopWorker.validate_osworld_cfg(cfg)
    print(json.dumps(OmegaConf.to_container(cfg, resolve=True), indent=2))

    cluster = Cluster(cluster_cfg=cfg.cluster)
    component_placement = ModelParallelComponentPlacement(cfg, cluster)

    rollout_worker_cls = get_rollout_backend_worker(cfg)
    rollout_placement_strategy = component_placement.get_strategy("rollout")
    rollout_group = rollout_worker_cls.create_group(cfg, component_placement).launch(
        cluster,
        name=cfg.rollout.group_name,
        placement_strategy=rollout_placement_strategy,
    )
    rollout_placements = rollout_placement_strategy.get_placement(cluster)

    agentloop_placement_strategy = NodePlacementStrategy(
        [placement.cluster_node_rank for placement in rollout_placements]
    )
    agentloop_group = OSWorldAgentLoopWorker.create_group(
        cfg, component_placement
    ).launch(
        cluster,
        name=cfg.agentloop.group_name,
        placement_strategy=agentloop_placement_strategy,
    )

    from rlinf.workers.rollout.session_server.server_worker import SessionServerWorker
    from rlinf.workers.rollout.sglang.router_worker import SGLangRouterWorker

    rollout_node_ranks = list(
        dict.fromkeys(placement.cluster_node_rank for placement in rollout_placements)
    )
    num_servers = cfg.session_server.num_servers
    session_servers = [
        SessionServerWorker.create_group(cfg, server_index).launch(
            cluster,
            name=(
                cfg.session_server.group_name
                if num_servers == 1
                else f"{cfg.session_server.group_name}_{server_index}"
            ),
            placement_strategy=NodePlacementStrategy(
                [rollout_node_ranks[server_index % len(rollout_node_ranks)]]
            ),
        )
        for server_index in range(num_servers)
    ]
    session_router = SGLangRouterWorker.create_group(cfg, cfg.rollout.router).launch(
        cluster,
        name="SessionServerRouter",
        placement_strategy=NodePlacementStrategy([rollout_node_ranks[0]]),
    )

    actor_placement_strategy = component_placement.get_strategy("actor")
    actor_worker_cls = get_ma_actor_worker(cfg)
    actor_group = actor_worker_cls.create_group(cfg, component_placement).launch(
        cluster, name=cfg.actor.group_name, placement_strategy=actor_placement_strategy
    )

    tokenizer = hf_tokenizer(cfg.actor.tokenizer.tokenizer_model)
    train_ds, val_ds = build_osworld_datasets(cfg, tokenizer)

    singleton_placement = NodePlacementStrategy([0])
    tool_worker_name = str(cfg.agentloop.get("osworld_tool_worker_name", "osworld"))
    tool_workers = {
        OSWorldEnvToolWorker.create_group(cfg).launch(
            cluster,
            name=tool_worker_name,
            placement_strategy=singleton_placement,
        ): ToolWorkerInfo(
            tool_names=list(OSWorldEnvToolWorker.TOOL_NAMES),
            has_session=True,
        ),
    }

    rollout_buffer = RolloutBufferWorker.create_group(cfg, train_ds).launch(
        cluster,
        name="RolloutBuffer",
        placement_strategy=singleton_placement,
    )

    runner = AsyncAgentRunner(
        cfg=cfg,
        placement=component_placement,
        train_dataset=train_ds,
        val_dataset=val_ds,
        rollout=rollout_group,
        inference=None,
        actor=actor_group,
        reward=None,
        agent_loop=agentloop_group,
        tool_workers=tool_workers,
        rollout_buffer=rollout_buffer,
        session_servers=session_servers,
        session_router=session_router,
    )
    runner.init_workers()
    runner.run()


if __name__ == "__main__":
    main()
