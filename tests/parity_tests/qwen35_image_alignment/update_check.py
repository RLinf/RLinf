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
"""Take one optimizer step on saved rollout rows using the agent worker's loss."""

import argparse
import json
import math
import os
from pathlib import Path

import ray
import torch
from hydra import compose, initialize_config_dir
from megatron.core import parallel_state
from megatron.core.distributed import finalize_model_grads

from rlinf.config import validate_cfg
from rlinf.data.schema.reasoning_results import DynamicRolloutResult
from rlinf.scheduler import (
    AcceleratorUtil,
    Cluster,
    FlexiblePlacementStrategy,
    Worker,
)
from rlinf.utils.placement import ModelParallelComponentPlacement
from rlinf.workers.actor.ma_megatron_actor_worker import MAMegatronActor
from rlinf.workers.critic.ma_megatron_critic_worker import MAMegatronCritic


def update(worker, rows_file: str, critic: bool) -> dict:
    """Run one actor or critic optimizer update on saved image-aligned episodes."""
    groups = torch.load(rows_file, map_location="cpu", weights_only=True)
    dp_rank = parallel_state.get_data_parallel_rank()
    dp_size = parallel_state.get_data_parallel_world_size()
    turns = [turn for group in groups[dp_rank::dp_size] for turn in group]
    if not turns:
        raise RuntimeError(
            f"No rollout turns assigned to dp_rank={dp_rank} "
            f"(dp_size={dp_size}, groups={len(groups)})."
        )
    batch = DynamicRolloutResult(
        group_id=dp_rank,
        num_sequence=len(turns),
        group_size=1,
        idx_to_traj=[i // 2 for i in range(len(turns))],
        input_ids=[t["prompt_ids"] + t["output_ids"] for t in turns],
        prompt_lengths=[len(t["prompt_ids"]) for t in turns],
        response_lengths=[len(t["output_ids"]) for t in turns],
        is_end=[i % 2 == 1 for i in range(len(turns))],
        multi_modal_inputs=[t["multi_modal_inputs"] for t in turns],
        rollout_logprobs=[t["logprobs"] for t in turns],
    ).to_actor_batch()
    model = worker.model[0]
    model.train()
    worker.optimizer.zero_grad()
    model.zero_grad_buffer()
    forward = worker.get_forward_step_func()
    mask = batch["response_mask"]
    if critic:
        worker.return_loss = False
        with torch.no_grad():
            output, collect = forward(iter([batch]), model)
            old = collect(output)
        batch["values"] = old
        batch["returns"] = [
            value + selected.float() for value, selected in zip(old, mask, strict=True)
        ]
    else:
        if worker.cfg.algorithm.recompute_logprobs:
            worker.return_loss = False
            with torch.no_grad():
                output, collect = forward(iter([batch]), model)
                old = collect(output)
            batch["recomputed_logprobs"] = old
        batch["advantages"] = [selected.float() for selected in mask]
        batch["loss_scales"] = [torch.ones_like(row) for row in batch["advantages"]]
    worker.return_loss = True
    output, loss_fn = forward(iter([batch]), model)
    loss, metrics = loss_fn(output)
    parity = {}
    if not critic and not worker.cfg.algorithm.recompute_logprobs:
        ratio = float(metrics["actor/ratio"].item())
        ratio_abs = float(metrics["actor/ratio_abs"].item())
        approx_kl = float(metrics["actor/approx_kl"].item())
        if not (
            math.isfinite(ratio)
            and math.isfinite(ratio_abs)
            and math.isfinite(approx_kl)
            and ratio_abs <= 0.15
        ):
            raise RuntimeError(
                "Rollout/training logprob drift exceeds tolerance: "
                f"actor/ratio={ratio:.4f}, actor/ratio_abs={ratio_abs:.4f}, "
                f"actor/approx_kl={approx_kl:.4f}"
            )
        parity = {
            "ratio": ratio,
            "ratio_abs": ratio_abs,
            "approx_kl": approx_kl,
        }
    loss.backward()
    finalize_model_grads(worker.model)
    module = worker.get_model_module_list()[0]
    key = (
        "output_layer.weight"
        if critic
        else "language_model.decoder.layers.0.mlp.linear_fc1.weight"
    )
    parameter = next(
        p for name, p in module.named_parameters() if key in name and p.requires_grad
    )
    before = parameter.detach().clone()
    ok, norm, _, _ = worker.optimizer_step(1)
    changed = (parameter.detach() != before).count_nonzero().item()
    if not (
        ok and changed and torch.isfinite(loss) and math.isfinite(norm) and norm > 0
    ):
        raise RuntimeError(
            f"Optimizer update failed: loss={loss.item()}, grad_norm={norm}, changed={changed}"
        )
    return {
        "rank": torch.distributed.get_rank(),
        "loss": loss.item(),
        "grad_norm": float(norm),
        "changed": changed,
        **parity,
    }


class AlignedActor(MAMegatronActor):
    def update_images(self, rows_file: str) -> dict:
        return update(self, rows_file, False)


class AlignedCritic(MAMegatronCritic):
    def update_images(self, rows_file: str) -> dict:
        return update(self, rows_file, True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-name", default="image_alignment")
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--role", choices=["actor", "critic"], required=True)
    args, hydra_overrides = parser.parse_known_args()

    cards = None
    visible_gpus: list[int] = []
    placement_overrides = []
    has_actor_override = any(
        ov.startswith("cluster.component_placement.actor=") for ov in hydra_overrides
    )
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        cards = Worker.torch_platform.device_count()
        visible_gpus = AcceleratorUtil.get_visible_devices(
            AcceleratorUtil.get_accelerator_type()
        )
        if not has_actor_override:
            if cards not in (2, 8):
                parser.error(
                    f"Expected 2 or 8 visible GPUs via CUDA_VISIBLE_DEVICES, got {cards}."
                )
            placement_overrides = [f"cluster.component_placement.actor=0-{cards - 1}"]

    here = Path(__file__).resolve().parent
    with initialize_config_dir(version_base=None, config_dir=str(here)):
        cfg = compose(
            config_name=args.config_name,
            overrides=[*placement_overrides, *hydra_overrides],
        )
    if not cfg.rollout.model.model_path:
        parser.error(
            "Set rollout.model.model_path=/path/to/Qwen3.5-4B via Hydra override."
        )
    model_path = Path(str(cfg.rollout.model.model_path)).expanduser()
    if model_path.exists():
        cfg.rollout.model.model_path = str(model_path.resolve())
    try:
        cfg = validate_cfg(cfg)
        cluster = Cluster(cluster_cfg=cfg.cluster)
        placement = ModelParallelComponentPlacement(cfg, cluster)
        strategy = placement.get_strategy(args.role)
        slots = strategy.get_placement(cluster)
        if (
            not has_actor_override
            and visible_gpus
            and len(visible_gpus) == len(slots)
            and all(0 <= g < cluster.num_accelerators for g in visible_gpus)
            and {s.local_accelerator_rank for s in slots} != set(visible_gpus)
        ):
            strategy = FlexiblePlacementStrategy([[g] for g in visible_gpus])
            slots = strategy.get_placement(cluster)
        if len(slots) not in (2, 8):
            raise RuntimeError(
                f"Expected 2 or 8 Ray placement slots, got {len(slots)}: {slots}."
            )
        if cards is not None and len(slots) > cards:
            raise RuntimeError(
                f"Ray placement requires {len(slots)} GPUs, only {cards} visible."
            )
        cls = AlignedCritic if args.role == "critic" else AlignedActor
        group = cls.create_group(cfg, placement).launch(
            cluster,
            name=f"ImageAligned{args.role}",
            placement_strategy=strategy,
        )
        group.init_worker().wait()
        print(
            json.dumps(
                {
                    "role": args.role,
                    "ranks": group.update_images(str(args.rows.resolve())).wait(),
                }
            ),
            flush=True,
        )
    finally:
        ray.shutdown()
