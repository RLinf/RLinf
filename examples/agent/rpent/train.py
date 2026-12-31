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

"""Launch synchronous or collocated asynchronous GRPO training for RPent."""

from pathlib import Path

import hydra
from omegaconf import OmegaConf

from rlinf.agents.rpent import (
    RPentAgentLoopWorker,
    mixed_simulators,
    mixed_training_dataset,
)
from rlinf.config import validate_cfg
from rlinf.data.datasets.reasoning import create_reasoning_datasets
from rlinf.models.tokenization.hf import hf_tokenizer
from rlinf.runners.rpent_runner import (
    RPentAsyncGRPORunner,
    RPentGRPORunner,
    validate_rpent_runner_mode,
)
from rlinf.scheduler import Cluster, NodePlacementStrategy
from rlinf.utils.placement import ModelParallelComponentPlacement
from rlinf.utils.utils import output_redirector
from rlinf.workers.rollout.utils import get_rollout_backend_worker
from rlinf.workers.rollout_buffer.rollout_buffer_worker import RolloutBufferWorker


def _env_vars(section) -> dict[str, str] | None:
    if not section:
        return None
    raw = section.get("env_vars")
    if not raw:
        return None
    resolved = OmegaConf.to_container(raw, resolve=True)
    return {k: str(v) for k, v in resolved.items() if v is not None} or None


@hydra.main(
    version_base="1.1",
    config_path="config",
    config_name="train_qwen3.8_27b_rpent_async_grpo_stage1_5env_rua_r1_128gpu",
)
@output_redirector
def main(cfg) -> None:
    async_mode = validate_rpent_runner_mode(cfg.runner)
    from rlinf.workers.actor.ma_megatron_actor_worker import MAMegatronActor

    cfg = validate_cfg(cfg)
    log_dir = Path(cfg.runner.logger.log_path)
    log_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, log_dir / "config.yaml", resolve=True)

    tokenizer = hf_tokenizer(cfg.actor.tokenizer.tokenizer_model)
    simulators = mixed_simulators(cfg)
    if simulators:
        train_ds, val_ds = mixed_training_dataset(cfg, tokenizer, simulators)
    else:
        train_ds, val_ds = create_reasoning_datasets(cfg, tokenizer)

    cluster = Cluster(cluster_cfg=cfg.cluster)
    placement = ModelParallelComponentPlacement(cfg, cluster)

    rollout = (
        get_rollout_backend_worker(cfg)
        .create_group(cfg, placement)
        .launch(
            cluster,
            name=cfg.rollout.group_name,
            placement_strategy=placement.get_strategy("rollout"),
            env_vars=_env_vars(cfg.rollout),
        )
    )
    agent_loop = RPentAgentLoopWorker.create_group(cfg, placement).launch(
        cluster,
        name=cfg.agentloop.group_name,
        placement_strategy=placement.get_strategy("agentloop"),
        env_vars=_env_vars(cfg.agentloop),
    )
    actor = MAMegatronActor.create_group(cfg, placement).launch(
        cluster,
        name=cfg.actor.group_name,
        placement_strategy=placement.get_strategy("actor"),
        env_vars=_env_vars(cfg.actor),
    )

    if async_mode:
        buffer_env = _env_vars(cfg.agentloop)
        session_server_env = {
            **(buffer_env or {}),
            **(_env_vars(cfg.get("session_server", None)) or {}),
        } or None
        rollout_buffer = RolloutBufferWorker.create_group(cfg, train_ds).launch(
            cluster,
            name="RolloutBuffer",
            placement_strategy=NodePlacementStrategy([0]),
            env_vars=buffer_env,
        )
        session_servers = None
        session_router = None
        if OmegaConf.select(cfg, "session_server.enable", default=False):
            from rlinf.workers.rollout.session_server.server_worker import (
                SessionServerWorker,
            )
            from rlinf.workers.rollout.sglang.router_worker import SGLangRouterWorker

            rollout_placements = placement.get_strategy("rollout").get_placement(
                cluster
            )
            rollout_node_ranks = list(
                dict.fromkeys(p.cluster_node_rank for p in rollout_placements)
            )
            num_servers = int(cfg.session_server.num_servers)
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
                    env_vars=session_server_env,
                )
                for server_index in range(num_servers)
            ]
            session_router = SGLangRouterWorker.create_group(
                cfg, cfg.rollout.router
            ).launch(
                cluster,
                name="SessionServerRouter",
                placement_strategy=NodePlacementStrategy([rollout_node_ranks[0]]),
                env_vars=buffer_env,
            )
        runner = RPentAsyncGRPORunner(
            simulators=simulators,
            cfg=cfg,
            placement=placement,
            train_dataset=train_ds,
            val_dataset=val_ds,
            rollout=rollout,
            inference=None,
            actor=actor,
            reward=None,
            agent_loop=agent_loop,
            rollout_buffer=rollout_buffer,
            session_servers=session_servers,
            session_router=session_router,
        )
    else:
        runner = RPentGRPORunner(
            simulators=simulators,
            cfg=cfg,
            placement=placement,
            train_dataset=train_ds,
            val_dataset=val_ds,
            rollout=rollout,
            inference=None,
            actor=actor,
            reward=None,
            agent_loop=agent_loop,
            critic=None,
        )
    runner.init_workers()
    runner.run()


if __name__ == "__main__":
    main()
