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

"""FSDP actor worker for DiffusionART."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from rlinf.algorithms.diffusion.art import (
    art_guidance_metrics,
    art_state_clusters,
    art_trajectory_guidance,
    compute_art_loss,
    prepare_art_training_inputs,
    prompt_disjoint_windows,
    select_art_training_timesteps,
)
from rlinf.config import DIFFUSION_MODELS, SupportedModel
from rlinf.scheduler.worker.worker import Worker
from rlinf.utils.distributed import all_reduce_dict
from rlinf.utils.metric_utils import (
    append_to_dict,
    compute_loss_mask,
    compute_rollout_metrics,
)
from rlinf.utils.nested_dict_process import (
    process_nested_dict_for_train,
    put_tensor_device,
    split_dict_to_chunk,
)
from rlinf.utils.utils import clear_memory
from rlinf.workers.actor.fsdp_diffusion_policy_worker import (
    EmbodiedDiffusionFSDPPolicy,
    index_nested_batch,
)

_ROLLOUT_BOOKKEEPING_KEYS = frozenset(
    {"chains", "denoise_inds", "action", "model_action"}
)


def _art_mask_count_metrics(counts: torch.Tensor, prefix: str) -> dict[str, float]:
    """Reduce ratios after pooling active, masked, and outward item counts."""
    active, masked, outward, movement_score = counts.tolist()
    return {
        f"{prefix}/active_count": active,
        f"{prefix}/mask_frac_global": masked / max(active, 1),
        f"{prefix}/outward_frac_global": outward / max(active, 1),
        f"{prefix}/movement_score_active": movement_score / max(active, 1),
    }


@torch.no_grad()
def _art_cluster_metrics(
    labels: torch.Tensor,
    seeds: torch.Tensor,
    features: torch.Tensor,
    episodes: torch.Tensor,
    decisions: torch.Tensor,
    eligible: torch.Tensor,
    group_size: int,
    active: torch.Tensor,
) -> dict[str, float]:
    """Describe clusters from one global clustering; every rank reports the same values."""
    clustered = labels >= 0
    count = len(seeds)
    metrics = {
        "actor/cluster_count": float(count),
        "actor/cluster_row_frac": clustered.sum().item()
        / max(eligible.sum().item(), 1),
    }
    if not count:
        return metrics
    members = labels[clustered]

    def extremes(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        values = values[clustered]
        low = values.new_full((count,), torch.iinfo(values.dtype).max)
        high = values.new_full((count,), torch.iinfo(values.dtype).min)
        return (
            low.scatter_reduce_(0, members, values, reduce="amin"),
            high.scatter_reduce_(0, members, values, reduce="amax"),
        )

    first_decision, last_decision = extremes(decisions)
    first_reset, last_reset = extremes(episodes // group_size)
    metrics.update(
        {
            "actor/cluster_size_mean": torch.bincount(members, minlength=count)
            .float()
            .mean()
            .item(),
            "actor/cluster_seed_distance_mean": (
                features[clustered] - features[seeds[members]]
            )
            .norm(dim=1)
            .mean()
            .item(),
            "actor/cluster_decision_span_mean": (last_decision - first_decision)
            .float()
            .mean()
            .item(),
            "actor/cluster_cross_reset_frac": (last_reset != first_reset)
            .float()
            .mean()
            .item(),
            "actor/cluster_active_frac": active.float().mean().item(),
        }
    )
    return metrics


class EmbodiedARTFSDPPolicy(EmbodiedDiffusionFSDPPolicy):
    """FSDP policy worker for DiffusionART with complete-group covariance guidance."""

    @Worker.timer("actor/compute_adv")
    def compute_advantages_and_returns(self) -> dict[str, float]:
        """Report rollout metrics; ART builds covariance guidance directly in training."""
        (self.rollout_batch,) = self.env_batches.values()
        self.env_batches = {}
        metrics = compute_rollout_metrics(self.rollout_batch)
        metrics.update(self._group_success_metrics)
        return metrics

    @Worker.timer("run_training")
    def run_training(self) -> dict[str, float]:
        """Prepare frozen ART guidance and run disjoint multi-timestep updates."""
        generator = torch.Generator().manual_seed(
            self.cfg.actor.seed + self.version + self._rank
        )
        action_trajectories = (
            SupportedModel(self.cfg.actor.model.model_type) not in DIFFUSION_MODELS
        )
        if action_trajectories:
            preparation_metrics, has_guidance, windows = (
                self._prepare_art_trajectory_training_inputs(generator)
            )
            select_art_training_timesteps(
                self.rollout_batch["forward_inputs"],
                config=self.cfg.algorithm,
                generator=generator,
            )
        else:
            endpoints = self.rollout_batch["forward_inputs"]["art_endpoint"]
            rollout_size = endpoints.shape[0] * endpoints.shape[1]
            self.rollout_batch = process_nested_dict_for_train(
                self.rollout_batch, torch.arange(rollout_size)
            )
            preparation_metrics, has_guidance = prepare_art_training_inputs(
                self.rollout_batch["forward_inputs"],
                self.rollout_batch["rewards"],
                config=self.cfg.algorithm,
                generator=generator,
            )
            row_windows = prompt_disjoint_windows(
                torch.arange(rollout_size) // int(self.cfg.algorithm.group_size),
                updates=int(self.cfg.algorithm.get("art_updates_per_rollout", 2)),
                order=torch.randperm(rollout_size, generator=generator).tolist(),
            )
            windows = tuple(
                torch.tensor(rows, dtype=torch.long) for rows in row_windows
            )

        active = torch.tensor(float(has_guidance), device=self.device)
        torch.distributed.all_reduce(active, op=torch.distributed.ReduceOp.MAX)
        has_guidance = bool(active.item())
        preparation_metrics["actor/skipped_zero_guidance"] = float(not has_guidance)
        if not has_guidance:
            self.rollout_batch = None
            clear_memory()
            return all_reduce_dict(
                preparation_metrics, op=torch.distributed.ReduceOp.AVG
            )

        self._ensure_training_state_loaded()
        self._precompute_old_velocities()
        self.model.train()

        metrics: dict[str, list[float]] = {}
        mask_counts = torch.zeros(4, device=self.device, dtype=torch.float64)
        for key, value in preparation_metrics.items():
            append_to_dict(metrics, {key: value})

        micro_batch_size = int(self.cfg.actor.micro_batch_size)
        expected_window_size = self.cfg.actor.global_batch_size // self._world_size
        assert (
            self.cfg.actor.global_batch_size % (micro_batch_size * self._world_size)
            == 0
        ), "global_batch_size is not divisible by micro_batch_size * world_size"

        for update_index, window_rows in enumerate(windows, start=1):
            window_batch = self._index_nested(self.rollout_batch, window_rows)
            window_size = window_rows.numel()
            assert window_size == expected_window_size, (
                f"ART window has {window_size} rows on this rank; expected "
                f"{expected_window_size} from actor.global_batch_size."
            )
            assert window_size % micro_batch_size == 0, (
                f"ART window size {window_size} must be divisible by "
                f"actor.micro_batch_size {micro_batch_size}."
            )
            loss_scale = self._window_loss_scale(window_batch)
            if loss_scale is None:
                del window_batch
                continue

            num_train_timesteps = window_batch["forward_inputs"]["art_states"].shape[1]
            micro_batches = split_dict_to_chunk(
                window_batch, window_size // micro_batch_size
            )
            del window_batch
            self.gradient_accumulation = len(micro_batches) * num_train_timesteps

            self.optimizer.zero_grad()
            update_mask_counts = torch.zeros_like(mask_counts)
            backward_index = 0
            for idx, micro_batch in enumerate(micro_batches):
                forward_inputs = micro_batch["forward_inputs"]
                model_inputs = put_tensor_device(
                    self._model_forward_inputs(forward_inputs), self.device
                )
                guidance_direction = forward_inputs["art_guidance_direction"].to(
                    self.device
                )
                guidance_magnitude = forward_inputs["art_guidance_magnitude"].to(
                    self.device
                )
                coordinate_mask = forward_inputs.get("art_coordinate_mask")
                if coordinate_mask is not None:
                    coordinate_mask = coordinate_mask.to(self.device)
                micro_batches[idx] = None
                del micro_batch

                for timestep_index in range(num_train_timesteps):
                    backward_index += 1
                    backward_ctx = self.before_micro_batch(
                        self.model,
                        is_last_micro_batch=(
                            backward_index == self.gradient_accumulation
                        ),
                    )
                    states = forward_inputs["art_states"][:, timestep_index].to(
                        self.device
                    )
                    sigmas = forward_inputs["art_sigmas"][:, timestep_index].to(
                        self.device
                    )
                    sigmas_next = forward_inputs["art_sigmas_next"][
                        :, timestep_index
                    ].to(self.device)
                    old_velocity = forward_inputs["art_old_velocity"][
                        :, timestep_index
                    ].to(self.device)

                    velocity = self.forward_velocity(model_inputs, states, sigmas)
                    if coordinate_mask is not None:
                        chunk, dims = guidance_direction.shape[1:]
                        velocity = velocity[:, :chunk, :dims]
                        old_velocity = old_velocity[:, :chunk, :dims]

                    loss, step_metrics = compute_art_loss(
                        velocity,
                        old_velocity,
                        sigmas,
                        sigmas_next,
                        guidance_direction,
                        guidance_magnitude,
                        config=self.cfg.algorithm,
                        coordinate_mask=coordinate_mask,
                    )
                    update_mask_counts += torch.tensor(
                        [
                            step_metrics[f"actor/{key}_count"]
                            if key == "active"
                            else step_metrics.pop(f"actor/{key}_count")
                            for key in (
                                "active",
                                "masked",
                                "outward",
                                "movement_score_sum",
                            )
                        ],
                        device=self.device,
                    )
                    scaled_loss = loss * loss_scale / self.gradient_accumulation
                    if coordinate_mask is not None:
                        step_metrics["actor/art_loss"] *= loss_scale
                        step_metrics["actor/total_loss"] *= loss_scale
                    with backward_ctx:
                        self.grad_scaler.scale(scaled_loss).backward()
                    append_to_dict(metrics, step_metrics)
                    del loss, scaled_loss, step_metrics

                del (
                    forward_inputs,
                    model_inputs,
                    guidance_direction,
                    guidance_magnitude,
                    coordinate_mask,
                )
            del micro_batches

            self.torch_platform.empty_cache()
            grad_norm, lr_list = self.optimizer_step()
            mask_counts += update_mask_counts
            counts = update_mask_counts.clone()
            torch.distributed.all_reduce(counts)
            append_to_dict(
                metrics, _art_mask_count_metrics(counts, f"actor/u{update_index}")
            )
            append_to_dict(
                metrics, self.build_optimizer_step_metrics(grad_norm, lr_list)
            )

        self.lr_scheduler.step()
        self.optimizer.zero_grad()
        self.rollout_batch = None
        clear_memory()
        torch.distributed.all_reduce(mask_counts)
        mean_metrics = self._reduce_training_metrics(metrics)
        mean_metrics.update(_art_mask_count_metrics(mask_counts, "actor"))
        return mean_metrics

    def _precompute_old_velocities(self) -> None:
        """Replay frozen pre-update velocities on the actor so numerics match."""
        forward_inputs = self.rollout_batch["forward_inputs"]
        forward_inputs["art_old_velocity"] = self.replay_velocities(
            self._model_forward_inputs(forward_inputs),
            forward_inputs["art_states"],
            forward_inputs["art_sigmas"],
        )

    def _window_loss_scale(self, window_batch: dict[str, Any]) -> float | None:
        """Scale trajectory windows by active chunk count; skip all-masked windows."""
        coordinate_mask = window_batch["forward_inputs"].get("art_coordinate_mask")
        if coordinate_mask is None:
            return 1.0
        valid_count = (
            coordinate_mask.flatten(1)
            .any(1)
            .sum()
            .to(device=self.device, dtype=torch.float32)
        )
        torch.distributed.all_reduce(valid_count)
        if valid_count.item() == 0:
            return None
        return self._world_size * coordinate_mask.shape[0] / valid_count.item()

    @staticmethod
    def _reduce_training_metrics(metrics: dict[str, list[float]]) -> dict[str, float]:
        """Weight active-only metrics across micro-batches and actor ranks."""
        active_counts = metrics.pop("actor/active_count")
        active_metric_sums = {
            key: sum(
                value * count
                for value, count in zip(metrics.pop(key), active_counts, strict=True)
            )
            for key in (
                "actor/unmasked_loss",
                "actor/mask_frac",
                "actor/outward_frac",
            )
        }
        local_metrics = {
            key: sum(values) if key.endswith("_count") else np.mean(values)
            for key, values in metrics.items()
        }
        local_metrics.update(active_metric_sums)
        local_metrics["actor/active_count"] = sum(active_counts)
        reduced_metrics = all_reduce_dict(
            local_metrics, op=torch.distributed.ReduceOp.SUM
        )
        active_count = max(reduced_metrics.pop("actor/active_count"), 1)
        world_size = torch.distributed.get_world_size()
        return {
            key: value / (active_count if key in active_metric_sums else world_size)
            for key, value in reduced_metrics.items()
        }

    def _art_covariance_options(self) -> dict[str, Any]:
        defaults = {
            "art_covariance_reduction": "unbiased",
            "art_direction_mode": "historical",
            "art_scale_mode": "unit_normalized_covariance",
            "art_guidance_gain": 1.0,
            "art_zero_signal_mode": "exact",
            "art_zero_signal_atol": 0.0,
            "art_eps": 1e-5,
        }
        return {
            (
                "reduction"
                if key == "art_covariance_reduction"
                else key.removeprefix("art_")
            ): self.cfg.algorithm.get(key, default)
            for key, default in defaults.items()
        }

    @torch.no_grad()
    def _prepare_art_trajectory_training_inputs(
        self, generator: torch.Generator
    ) -> tuple[dict[str, float], bool, tuple[torch.Tensor, ...]]:
        """Flatten embodied trajectory decisions and attach their frozen guidance."""
        batch = self.rollout_batch
        forward_inputs = batch["forward_inputs"]
        endpoints = forward_inputs["art_endpoint"]
        group_size = int(self.cfg.algorithm.group_size)
        action_mask, _ = compute_loss_mask(batch["dones"])
        if action_mask.shape != endpoints.shape[:3]:
            raise ValueError(
                "ART termination masks must match the executed action chunks"
            )
        episode_returns = torch.where(action_mask, batch["rewards"], 0.0).sum((0, 2))
        if batch.get("loss_mask") is not None:
            action_mask = action_mask & batch["loss_mask"]
        decisions, episodes = endpoints.shape[:2]
        anchors = forward_inputs.pop("art_anchor")
        preparation_metrics: dict[str, float] = {}
        if self.cfg.algorithm.get("art_grouping", "index") == "cluster":
            returns_to_go = (
                torch.where(action_mask, batch["rewards"], 0.0)
                .sum(-1)
                .flip(0)
                .cumsum(0)
                .flip(0)
            )
            guidance, preparation_metrics = self._art_cluster_guidance(
                endpoints, anchors, returns_to_go, action_mask, forward_inputs
            )
        else:
            guidance = art_trajectory_guidance(
                endpoints - anchors.to(endpoints),
                episode_returns,
                action_mask,
                group_size,
                **self._art_covariance_options(),
            )
        episode_windows = prompt_disjoint_windows(
            torch.arange(episodes) // group_size,
            updates=int(self.cfg.algorithm.get("art_updates_per_rollout", 2)),
            order=torch.randperm(episodes, generator=generator).tolist(),
        )
        windows = []
        for rows in episode_windows:
            indices = (
                torch.arange(decisions)[:, None] * episodes + torch.tensor(rows)[None]
            ).reshape(-1)
            windows.append(indices[torch.randperm(len(indices), generator=generator)])

        self.rollout_batch = process_nested_dict_for_train(
            batch, torch.arange(decisions * episodes)
        )
        self.rollout_batch["forward_inputs"].update(
            art_guidance_direction=guidance["directions"].flatten(0, 1),
            art_guidance_magnitude=guidance["magnitudes"].flatten(0, 1),
            art_coordinate_mask=guidance["coordinate_mask"].flatten(0, 1),
        )
        return (
            {
                **preparation_metrics,
                **art_guidance_metrics(
                    guidance["stats"],
                    guidance["directions"].flatten(0, 1),
                    guidance["magnitudes"].flatten(0, 1),
                    episode_returns,
                    guidance["coordinate_mask"].flatten(0, 1),
                ),
                "actor/valid_chunk_frac": action_mask.any(-1).float().mean().item(),
                "actor/valid_action_frac": action_mask.float().mean().item(),
            },
            bool(guidance["stats"]["group_active"].any()),
            tuple(windows),
        )

    @torch.no_grad()
    def _art_cluster_guidance(
        self,
        endpoints: torch.Tensor,
        anchors: torch.Tensor,
        returns_to_go: torch.Tensor,
        action_mask: torch.Tensor,
        forward_inputs: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, float]]:
        """Group each live chunk with nearby states across all actor ranks."""
        algorithm = self.cfg.algorithm
        group_size = int(algorithm.group_size)
        local_episodes = endpoints.shape[1]
        endpoints = self._gather_episodes(endpoints)
        returns_to_go = self._gather_episodes(returns_to_go)
        action_mask = self._gather_episodes(action_mask)
        features = self._gather_episodes(forward_inputs["art_cluster_features"])
        buckets = self._gather_episodes(forward_inputs["art_cluster_bucket"])
        anchors = self._gather_episodes(anchors.to(endpoints))
        decisions, episodes = returns_to_go.shape
        eligible = action_mask[..., 0].clone()
        eligible[0] = False
        trajectories = torch.arange(episodes).expand(decisions, -1)
        labels, seeds = art_state_clusters(
            features.flatten(0, 1),
            buckets.flatten(0, 1),
            trajectories.flatten(),
            eligible.flatten(),
            radius=float(algorithm.art_cluster_radius),
            min_size=int(algorithm.art_cluster_min_size),
            max_size=group_size,
        )
        reset_groups = episodes // group_size
        kept_groups = reset_groups + len(seeds)
        groups = labels.reshape(decisions, episodes) + reset_groups
        groups[0] = torch.arange(episodes) // group_size
        unclustered = labels.reshape(decisions, episodes) < 0
        unclustered[0] = False
        groups[unclustered] = kept_groups
        action_mask = action_mask & ~unclustered[..., None]
        guidance = art_trajectory_guidance(
            endpoints - anchors,
            returns_to_go,
            action_mask,
            group_size,
            groups=groups,
            **self._art_covariance_options(),
        )
        metrics = _art_cluster_metrics(
            labels,
            seeds,
            features.flatten(0, 1),
            trajectories.flatten(),
            torch.arange(decisions).repeat_interleave(episodes),
            eligible.flatten(),
            group_size,
            guidance["stats"]["group_active"][reset_groups:kept_groups],
        )
        local = slice(self._rank * local_episodes, (self._rank + 1) * local_episodes)
        return (
            {
                "directions": guidance["directions"][:, local],
                "magnitudes": guidance["magnitudes"][:, local],
                "coordinate_mask": guidance["coordinate_mask"][:, local],
                "stats": {
                    key: value[:kept_groups] for key, value in guidance["stats"].items()
                },
            },
            metrics,
        )

    def _gather_episodes(self, value: torch.Tensor) -> torch.Tensor:
        """Concatenate every actor rank's episodes along dimension 1 in rank order."""
        if self._world_size == 1:
            return value.detach().cpu()
        wire_dtype = torch.uint8 if value.dtype == torch.bool else value.dtype
        local = value.to(device=self.device, dtype=wire_dtype).contiguous()
        parts = [torch.empty_like(local) for _ in range(self._world_size)]
        torch.distributed.all_gather(parts, local)
        return torch.cat(parts, dim=1).to(device=value.device, dtype=value.dtype)

    @staticmethod
    def _index_nested(value: Any, indices: torch.Tensor | slice) -> Any:
        return index_nested_batch(value, indices)

    @staticmethod
    def _model_forward_inputs(
        forward_inputs: dict[str, Any],
        indices: torch.Tensor | slice | None = None,
    ) -> dict[str, Any]:
        """Strip ART and rollout bookkeeping tensors, keeping model condition inputs."""
        inputs = {
            key: value
            for key, value in forward_inputs.items()
            if not key.startswith("art_") and key not in _ROLLOUT_BOOKKEEPING_KEYS
        }
        return inputs if indices is None else index_nested_batch(inputs, indices)
