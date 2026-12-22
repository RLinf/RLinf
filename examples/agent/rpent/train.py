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

"""Launch RPent R1 online RL training on RLinf's native AsyncAgentRunner."""

from __future__ import annotations

import json
from pathlib import Path

import hydra
import torch.multiprocessing as mp
from omegaconf import OmegaConf

from rlinf.agents.rpent import (
    RPentAgentLoopWorker,
    apply_rpent_buffer_defaults,
    create_rpent_datasets,
    parse_rpent_endpoint_list,
    parse_rpent_simulators,
    validate_rpent_pool_capacity,
)
from rlinf.config import validate_cfg
from rlinf.models.tokenization.hf import hf_tokenizer
from rlinf.runners.async_agent_runner import AsyncAgentRunner
from rlinf.scheduler import Cluster, NodePlacementStrategy
from rlinf.utils.placement import ModelParallelComponentPlacement
from rlinf.utils.utils import output_redirector
from rlinf.workers.rollout.utils import (
    get_rollout_backend_worker,
    launch_session_server,
)
from rlinf.workers.rollout_buffer.rollout_buffer_worker import RolloutBufferWorker

mp.set_start_method("spawn", force=True)


def _get_actor_worker(cfg):
    if cfg.actor.training_backend == "megatron":
        from rlinf.workers.actor.ma_megatron_actor_worker import MAMegatronActor

        return MAMegatronActor
    if cfg.actor.training_backend == "fsdp":
        from rlinf.workers.actor.ma_fsdp_actor_worker import MAFSDPActor

        return MAFSDPActor
    raise ValueError(
        f"Unsupported training backend for RPent actor: {cfg.actor.training_backend!r}"
    )


@hydra.main(
    version_base="1.1",
    config_path="config",
    config_name="train_qwen3.5_4b_rpent_libero",
)
@output_redirector
def main(cfg) -> None:
    if not OmegaConf.select(cfg, "runner.async_mode", default=False):
        raise ValueError(
            "RPent R1 black-box training uses RLinf's native AsyncAgentRunner "
            "(set runner.async_mode=true and session_server.enable=true)."
        )
    if not OmegaConf.select(cfg, "session_server.enable", default=False):
        raise ValueError(
            "RPent R1 black-box training requires session_server.enable=true."
        )

    simulators = parse_rpent_simulators(cfg)
    apply_rpent_buffer_defaults(cfg, simulators)
    cfg = validate_cfg(cfg)

    log_dir = Path(cfg.runner.logger.log_path)
    log_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, log_dir / "config.yaml", resolve=True)
    print(json.dumps(OmegaConf.to_container(cfg, resolve=True), indent=2))

    cluster = Cluster(cluster_cfg=cfg.cluster)
    placement = ModelParallelComponentPlacement(cfg, cluster)
    rollout_strategy = placement.get_strategy("rollout")
    rollout_placements = rollout_strategy.get_placement(cluster)

    if bool(OmegaConf.select(cfg, "tools.rpent.validate_pool_capacity", default=True)):
        raw_default_ep = OmegaConf.select(
            cfg, "tools.rpent.remote_toolkit_endpoint", default=None
        )
        default_eps = (
            parse_rpent_endpoint_list(
                raw_default_ep, "tools.rpent.remote_toolkit_endpoint"
            )
            if raw_default_ep
            else ()
        )
        raw_per_task_cap = OmegaConf.select(
            cfg, "rollout_buffer.max_inflight_episodes_per_task", default=None
        )
        per_task_cap = (
            {
                str(k): int(v)
                for k, v in OmegaConf.to_container(
                    raw_per_task_cap, resolve=True
                ).items()
            }
            if raw_per_task_cap
            else None
        )
        validate_rpent_pool_capacity(
            simulators=simulators,
            default_endpoints=default_eps,
            rollout_episodes=int(cfg.data.rollout_batch_size)
            * int(cfg.algorithm.group_size),
            group_size=int(cfg.algorithm.group_size),
            num_agent_workers=max(1, len(rollout_placements)),
            episodes_per_worker=OmegaConf.select(
                cfg, "tools.rpent.episodes_per_worker", default=None
            ),
            max_inflight_episodes=OmegaConf.select(
                cfg, "rollout_buffer.max_inflight_episodes", default=None
            ),
            max_inflight_episodes_per_task=per_task_cap,
        )

    rollout_worker_cls = get_rollout_backend_worker(cfg)
    rollout_group = rollout_worker_cls.create_group(cfg, placement).launch(
        cluster,
        name=cfg.rollout.group_name,
        placement_strategy=rollout_strategy,
    )

    agentloop_strategy = NodePlacementStrategy(
        [p.cluster_node_rank for p in rollout_placements]
    )
    agentloop_group = RPentAgentLoopWorker.create_group(cfg, placement).launch(
        cluster,
        name=cfg.agentloop.group_name,
        placement_strategy=agentloop_strategy,
    )

    session_server, session_router = launch_session_server(
        cfg, cluster, rollout_strategy
    )

    actor_worker_cls = _get_actor_worker(cfg)
    actor_group = actor_worker_cls.create_group(cfg, placement).launch(
        cluster,
        name=cfg.actor.group_name,
        placement_strategy=placement.get_strategy("actor"),
    )

    tokenizer = hf_tokenizer(cfg.actor.tokenizer.tokenizer_model)
    train_ds, val_ds = create_rpent_datasets(cfg, tokenizer, simulators)

    rollout_buffer = RolloutBufferWorker.create_group(cfg, train_ds).launch(
        cluster,
        name="RolloutBuffer",
        placement_strategy=NodePlacementStrategy([0]),
    )

    runner = AsyncAgentRunner(
        cfg=cfg,
        placement=placement,
        train_dataset=train_ds,
        val_dataset=val_ds,
        rollout=rollout_group,
        inference=None,
        actor=actor_group,
        reward=None,
        agent_loop=agentloop_group,
        tool_workers={},
        rollout_buffer=rollout_buffer,
        session_server=session_server,
        session_router=session_router,
    )
    runner.init_workers()
    runner.run()


if __name__ == "__main__":
    main()
