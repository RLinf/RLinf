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
from omegaconf.omegaconf import OmegaConf

from rlinf.config import validate_cfg
from rlinf.runners.embodied_eval_runner import EmbodiedEvalRunner
from rlinf.scheduler import Cluster
from rlinf.utils.logging import get_logger
from rlinf.utils.placement import EmbodiedComponentPlacement
from rlinf.workers.env.env_worker import EnvWorker
from rlinf.workers.rollout.utils import (
    get_rollout_backend_worker,
    launch_embodied_session_server,
)

mp.set_start_method("spawn", force=True)


@hydra.main(
    version_base="1.1",
    config_path="libero",
    config_name="libero_spatial_starvla_eval",
)
def main(cfg) -> None:
    cfg.runner.task_type = "embodied_eval"
    cfg = validate_cfg(cfg)
    print(json.dumps(OmegaConf.to_container(cfg, resolve=True), indent=2))

    cluster = Cluster(cluster_cfg=cfg.cluster)
    component_placement = EmbodiedComponentPlacement(cfg, cluster)

    # Create rollout worker group
    rollout_placement = component_placement.get_strategy("rollout")
    rollout_backend = cfg.rollout.get("rollout_backend", "huggingface")
    phyai_serving_mode = cfg.rollout.get("phyai", {}).get("serving_mode", "engine")
    rollout_worker_cls = get_rollout_backend_worker(cfg)
    rollout_group = rollout_worker_cls.create_group(cfg, component_placement).launch(
        cluster, name=cfg.rollout.group_name, placement_strategy=rollout_placement
    )
    session_server, session_router = launch_embodied_session_server(
        cfg, cluster, rollout_placement
    )

    # RTC rollout and environment workers share a separate request protocol.
    env_worker_cls = EnvWorker
    if cfg.runner.get("rtc", {}).get("enabled", False):
        from rlinf.workers.env.rtc_env_worker import RTCEnvWorker

        env_worker_cls = RTCEnvWorker
    # Create env worker group
    env_placement = component_placement.get_strategy("env")
    env_group = env_worker_cls.create_group(cfg).launch(
        cluster, name=cfg.env.group_name, placement_strategy=env_placement
    )

    service_group = None
    try:
        if rollout_backend == "phyai" and phyai_serving_mode == "gateway":
            gateway_url = cfg.rollout.phyai.get("gateway_url")
            if isinstance(gateway_url, str) and gateway_url.strip():
                gateway_urls = [gateway_url.strip().rstrip("/")]
                get_logger().info(
                    f"[eval] using external PhyAI Gateway: {gateway_urls[0]}"
                )
            else:
                from rlinf.workers.rollout.phyai.launcher import (
                    launch_phyai_gateway_and_server,
                )

                if "phyai_server" in component_placement.components:
                    server_placement = component_placement.get_strategy("phyai_server")
                else:
                    # Synchronous evaluation needs a single Gateway/model-server
                    # pair; rollout workers round-robin their HTTP requests onto
                    # it. Launch one single-GPU service worker on the first
                    # accelerator the rollout placement already uses, so the
                    # service follows the configured placement instead of
                    # hard-coding GPU 0.
                    from collections.abc import Mapping

                    from rlinf.scheduler.placement import PackedPlacementStrategy

                    rollout_ranks = sorted(
                        int(rank)
                        for rank in component_placement.get_hardware_ranks("rollout")
                    )
                    server_rank = rollout_ranks[0] if rollout_ranks else 0
                    rollout_node_group = None
                    for names, spec in cfg.cluster.component_placement.items():
                        if "rollout" in [c.strip() for c in str(names).split(",")]:
                            if isinstance(spec, Mapping) and "node_group" in spec:
                                ng = spec["node_group"]
                                rollout_node_group = (
                                    [s.strip() for s in ng.split(",")]
                                    if isinstance(ng, str) and "," in ng
                                    else ng
                                )
                            break
                    server_placement = PackedPlacementStrategy(
                        start_hardware_rank=server_rank,
                        end_hardware_rank=server_rank,
                        node_group=rollout_node_group,
                    )
                gateway_urls, service_group = launch_phyai_gateway_and_server(
                    cfg,
                    cluster,
                    placement_strategy=server_placement,
                    phyai_cfg=cfg.rollout.phyai,
                )
                get_logger().info(f"[eval] launched PhyAI Gateways: {gateway_urls}")

            rollout_group.set_phyai_server_urls(gateway_urls).wait()
        runner = EmbodiedEvalRunner(
            cfg=cfg,
            rollout=rollout_group,
            env=env_group,
            session_server=session_server,
            session_router=session_router,
        )
        runner.init_workers()
        runner.run()
    finally:
        if service_group is not None:
            try:
                service_group.stop().wait()
            except Exception as error:
                get_logger().warning(
                    f"[eval] failed to stop PhyAI service group cleanly: {error}"
                )


if __name__ == "__main__":
    main()
