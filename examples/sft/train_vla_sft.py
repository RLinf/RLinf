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
import logging

import hydra
import torch.multiprocessing as mp
from omegaconf import DictConfig, OmegaConf

from rlinf.config import SupportedModel, validate_cfg
from rlinf.runners.sft_runner import SFTRunner
from rlinf.scheduler import Cluster
from rlinf.utils.placement import HybridComponentPlacement
from rlinf.workers.sft.fsdp_vla_sft_worker import FSDPVlaSftWorker

mp.set_start_method("spawn", force=True)


def _sft_worker_class(model_cfg: DictConfig) -> type[FSDPVlaSftWorker]:
    if model_cfg.get("model_type") != SupportedModel.LINGBOTVLAV2.value:
        return FSDPVlaSftWorker

    source = model_cfg.get("trainability_source")
    if source != "official":
        raise ValueError(
            "LingBot-VLA V2 SFT requires actor.model.trainability_source=official, "
            f"got {source!r}."
        )

    from rlinf.models.embodiment.lingbotvlav2.sft_worker import (
        FSDPLingbotVLAV2OfficialSftWorker,
    )

    return FSDPLingbotVLAV2OfficialSftWorker


@hydra.main(
    version_base="1.1", config_path="config", config_name="maniskill_ppo_openvlaoft"
)
def main(cfg) -> None:
    worker_cls = _sft_worker_class(cfg.actor.model)
    cfg = validate_cfg(cfg)
    logging.info(json.dumps(OmegaConf.to_container(cfg, resolve=True), indent=2))

    cluster = Cluster(cluster_cfg=cfg.cluster)
    component_placement = HybridComponentPlacement(cfg, cluster)

    # Create actor worker group
    actor_placement = component_placement.get_strategy("actor")

    if cfg.actor.training_backend == "fsdp" or cfg.actor.training_backend == "fsdp2":
        actor_group = worker_cls.create_group(cfg).launch(
            cluster, name=cfg.actor.group_name, placement_strategy=actor_placement
        )

    else:
        raise ValueError(f"{cfg.actor.training_backend} backend is not supported yet")

    runner = SFTRunner(
        cfg=cfg,
        actor=actor_group,
    )

    runner.init_workers()
    runner.run()


if __name__ == "__main__":
    main()
