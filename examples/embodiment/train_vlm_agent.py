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

"""Entry script for disaggregated async multi-env Robot-Use VLM-as-Policy training.

Launches the unified RLinf agentic stack for multimodal embodied policies:
- ``SGLangWorker`` (server backend) + ``SGLangRouterWorker``
- ``SessionServerWorker`` (stateless ``/media/<digest>`` cache + incremental payload)
- One ``EnvServer`` per configured simulator in ``envs:`` (``robot_use_libero``,
  ``robot_use_robodojo``, or any registered ``Env``; supports cross-venv
  subprocesses, sandboxes, multi-node Ray shards, and external ``rlinf env serve``
  endpoints)
- ``EmbodiedVLMAgentLoopWorker`` driving ``EnvClient`` directly over HTTP transport
- ``RolloutBufferWorker`` (admission, DAPO equal-reward rejection, staleness)
- ``MAFSDPActor`` (FSDP2 + chunked FP32 LM head + ``reinforce``)
- ``AsyncAgentRunner``
"""

import json

import hydra
import torch.multiprocessing as mp
from omegaconf import OmegaConf

from rlinf.agents.embodied import (
    EmbodiedTaskDataset,
    EmbodiedVLMAgentLoopWorker,
    close_embodied_env_servers,
    launch_embodied_env_servers,
    resolve_embodied_envs_cfg,
)
from rlinf.config import validate_cfg
from rlinf.runners.async_agent_runner import AsyncAgentRunner
from rlinf.scheduler import Cluster, NodePlacementStrategy
from rlinf.utils.placement import ModelParallelComponentPlacement
from rlinf.utils.utils import output_redirector
from rlinf.workers.actor.ma_fsdp_actor_worker import MAFSDPActor
from rlinf.workers.rollout.utils import (
    get_rollout_backend_worker,
    launch_session_server,
)
from rlinf.workers.rollout_buffer.rollout_buffer_worker import RolloutBufferWorker

mp.set_start_method("spawn", force=True)


@hydra.main(version_base="1.1")
@output_redirector
def main(cfg) -> None:
    cfg = validate_cfg(cfg)
    print(json.dumps(OmegaConf.to_container(cfg, resolve=True), indent=2))

    assert cfg.runner.get("async_mode", False), (
        "train_vlm_agent.py requires runner.async_mode=True"
    )
    assert OmegaConf.select(cfg, "session_server.enable", default=False), (
        "train_vlm_agent.py requires session_server.enable=True"
    )

    cluster = Cluster(cluster_cfg=cfg.cluster)
    component_placement = ModelParallelComponentPlacement(cfg, cluster)

    # Rollout engines (SGLang server backend).
    rollout_worker_cls = get_rollout_backend_worker(cfg)
    rollout_placement_strategy = component_placement.get_strategy("rollout")
    rollout_group = rollout_worker_cls.create_group(cfg, component_placement).launch(
        cluster,
        name=cfg.rollout.group_name,
        placement_strategy=rollout_placement_strategy,
    )
    rollout_placements = rollout_placement_strategy.get_placement(cluster)
    rollout_node_ranks = list(
        dict.fromkeys(placement.cluster_node_rank for placement in rollout_placements)
    )

    # Launch (or connect to) unified EnvServer(s) for all configured environments.
    envs_cfg = resolve_embodied_envs_cfg(cfg)
    env_endpoints, env_server_manager = launch_embodied_env_servers(
        cfg, cluster, rollout_node_ranks
    )
    try:
        OmegaConf.update(cfg, "agentloop.env_endpoints", env_endpoints, force_add=True)

        # Embodied VLM AgentLoop workers on rollout nodes.
        agentloop_placement_strategy = NodePlacementStrategy(
            [placement.cluster_node_rank for placement in rollout_placements]
        )
        agentloop_group = EmbodiedVLMAgentLoopWorker.create_group(
            cfg, component_placement
        ).launch(
            cluster,
            name=cfg.agentloop.group_name,
            placement_strategy=agentloop_placement_strategy,
        )

        # Launch the unified multi-rank SessionServerGroup and router.
        session_server, session_router = launch_session_server(
            cfg, cluster, rollout_placement_strategy
        )

        # Disaggregated FSDP2 multi-agent actor.
        actor_placement_strategy = component_placement.get_strategy("actor")
        actor_group = MAFSDPActor.create_group(cfg, component_placement).launch(
            cluster,
            name=cfg.actor.group_name,
            placement_strategy=actor_placement_strategy,
        )

        # Multi-env embodied episode task dataset for RolloutBuffer.
        min_dataset_size = int(cfg.data.rollout_batch_size) * int(
            cfg.algorithm.get("max_num_gen_batches", 1)
        )
        has_task_quotas = bool(
            OmegaConf.select(cfg, "rollout_buffer.task_quotas", default=None)
        )
        train_ds = EmbodiedTaskDataset(
            envs_cfg=envs_cfg,
            min_size=min_dataset_size,
            balance_by_mix_weight=not has_task_quotas,
        )

        # RolloutBuffer on the head node owns dataloader, admission, DAPO
        # filtering, and staleness checks.
        rollout_buffer = RolloutBufferWorker.create_group(cfg, train_ds).launch(
            cluster,
            name="RolloutBuffer",
            placement_strategy=NodePlacementStrategy([0]),
        )

        runner = AsyncAgentRunner(
            cfg=cfg,
            placement=component_placement,
            train_dataset=train_ds,
            val_dataset=None,
            rollout=rollout_group,
            inference=None,
            actor=actor_group,
            reward=None,
            agent_loop=agentloop_group,
            rollout_buffer=rollout_buffer,
            tool_workers={},
            session_server=session_server,
            session_router=session_router,
            cluster=cluster,
        )

        runner.init_workers()
        runner.run()
    finally:
        close_embodied_env_servers(env_server_manager)


if __name__ == "__main__":
    main()
