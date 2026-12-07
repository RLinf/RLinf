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


import numpy as np
import torch
from omegaconf import DictConfig
from torch.utils.data import DataLoader, DistributedSampler

from rlinf.data.datasets.reward_model import RewardBinaryDataset
from rlinf.data.schema.reasoning_results import RolloutResult
from rlinf.hybrid_engines.fsdp.fsdp_model_manager import FSDPModelManager
from rlinf.models.tokenization.hf import hf_tokenizer
from rlinf.scheduler import (
    Channel,
    Cluster,
    Worker,
)
from rlinf.utils.distributed import all_reduce_dict
from rlinf.utils.down_sampling import down_sample_batch
from rlinf.utils.metric_utils import append_to_dict
from rlinf.utils.placement import (
    HybridComponentPlacement,
)
from rlinf.utils.utils import (
    clear_memory,
)
from rlinf.workers.reward.embodied_reward_worker import (  # noqa: F401
    EmbodiedRewardWorker,
)


class RewardWorker(Worker):
    """Reward Worker for inference during reasoning and agentic RL training."""

    def __init__(self, cfg: DictConfig):
        Worker.__init__(self)
        self.cfg = cfg
        self.placement = HybridComponentPlacement(cfg, Cluster())

    def init_worker(self):
        self.total_batch_size_per_dp = (
            self.cfg.data.rollout_batch_size
            * self.cfg.algorithm.get("group_size", 1)
            // self._world_size
        )
        self.do_down_sampling = self.cfg.algorithm.get("down_sampling", {}).get(
            "do_down_sampling", False
        )
        if self.do_down_sampling:
            self.down_sampling_config = self.cfg.algorithm.get("down_sampling", {}).get(
                "down_sampling_config", {}
            )

        if self.cfg.reward.use_reward_model:
            raise NotImplementedError
        else:
            from rlinf.algorithms.rewards import get_rule_based_reward_class

            self.rule_based_reward = get_rule_based_reward_class(
                self.cfg.reward.reward_type
            )(self.cfg.reward)

        if self.cfg.reward.get("tokenizer", None) is not None:
            self.tokenizer = hf_tokenizer(self.cfg.reward.tokenizer.tokenizer_model)

    @Worker.timer("compute_rewards")
    def compute_rewards(
        self, input_channel: Channel, output_channel: Channel, total_batch_size=None
    ):
        """Compute rewards for reasoning/agentic rollout batches.
        This method is used by the generic ``RewardWorker`` path. It consumes
        ``RolloutResult`` objects from ``input_channel`` until this worker has received
        its expected share of sequences, fills missing rewards with rule-based rewards,
        optionally applies down-sampling, and sends the processed ``RolloutResult`` to
        ``output_channel``.
        Unlike the embodied reward path, this method works on text/token rollout data
        and is bounded by ``total_batch_size_per_dp``.
        Args:
            input_channel: Channel that provides ``RolloutResult`` batches.
            output_channel: Channel used to send rewarded ``RolloutResult`` batches.
            total_batch_size: Optional global batch size. If provided, it is divided by
                the reward worker world size to determine this rank's receive quota.
        """
        recv_batch_size = 0
        if total_batch_size is None:
            total_batch_size_per_dp = self.total_batch_size_per_dp
        else:
            assert total_batch_size % self._world_size == 0, (
                f"Total batch size {total_batch_size} is not divisible by world size {self._world_size}"
            )
            total_batch_size_per_dp = total_batch_size // self._world_size
        while recv_batch_size < total_batch_size_per_dp:
            rollout_result: RolloutResult = input_channel.get()
            recv_batch_size += rollout_result.num_sequence
            if rollout_result.rewards is None:
                if self.cfg.reward.use_reward_model:
                    raise NotImplementedError
                else:
                    rollout_result.rewards = self._compute_rule_based_rewards(
                        rollout_result
                    )
            if self.do_down_sampling:
                if rollout_result.response_texts is None:
                    rollout_result.response_texts = [
                        self.tokenizer.decode(ids, skip_special_tokens=True)
                        for ids in rollout_result.response_ids
                    ]
                rollout_result = down_sample_batch(
                    rollout_result, self.down_sampling_config
                )
            # answer is not needed in training
            rollout_result.answers = None

            output_channel.put(rollout_result, async_op=True)

        assert recv_batch_size == total_batch_size_per_dp, (
            f"Expected {total_batch_size_per_dp} sequences from channel, but got {recv_batch_size}"
        )

    def _compute_rule_based_rewards(self, rollout_result: RolloutResult):
        # Decode only the generated tokens; response_ids are already the post-prompt tokens
        texts = rollout_result.response_texts
        if texts is None:
            texts = self.tokenizer.batch_decode(
                rollout_result.response_ids, skip_special_tokens=True
            )

        kwargs = {}
        if getattr(self.cfg.reward, "use_prompt", False):
            prompts = rollout_result.prompt_texts
            if prompts is None:
                prompts = self.tokenizer.batch_decode(
                    rollout_result.prompt_ids, skip_special_tokens=True
                )
            kwargs["prompts"] = prompts
        scores = self.rule_based_reward.get_reward(
            texts, rollout_result.answers, **kwargs
        )
        return (
            torch.as_tensor(scores, dtype=torch.float, device=torch.device("cpu"))
            .view(-1, 1)
            .flatten()
        )


class FSDPRewardWorker(FSDPModelManager, Worker):
    """FSDP-based worker for reward model training."""

    def __init__(self, cfg: DictConfig):
        Worker.__init__(self)
        super().__init__(cfg.actor, self._world_size, self._rank)

        self.cfg = cfg

        self.data_loader, self.val_loader = self.build_dataloader()

        # Training step counter for validation interval
        self._training_step = 0

        assert (
            self.cfg.actor.global_batch_size
            % (self.cfg.actor.micro_batch_size * self._world_size)
            == 0
        ), "global_batch_size is not divisible by micro_batch_size * world_size"

        self.gradient_accumulation = (
            self.cfg.actor.global_batch_size
            // self.cfg.actor.micro_batch_size
            // self._world_size
        )

    def model_provider_func(self):
        from rlinf.models.embodiment.reward import get_reward_model_class

        reward_cls = get_reward_model_class(self.cfg.actor.model.model_type)

        model_cfg = self.cfg.actor.model

        model = reward_cls(model_cfg)

        return model

    def init_worker(self):
        """Initialize model and optimizer using base class."""

        self.data_iter = iter(self.data_loader)

        self.setup_model_and_optimizer()

        self.logger.info(
            f"Initialized FSDPRewardWorker with "
            f"{sum(p.numel() for p in self.model.parameters())} parameters"
        )

    def build_dataloader(self) -> tuple[DataLoader, DataLoader]:
        """Build dataloaders from preprocessed train/val dataset files.

        The train loader drops incomplete batches, and the best checkpoint is
        chosen by validation accuracy, so both splits must be usable here.

        Raises:
            ValueError: If a rank gets fewer train samples than one micro
                batch, or validation is enabled and the val split is empty.
        """
        data_cfg = self.cfg.get("data", {})
        train_data_paths = data_cfg.get("train_data_paths")
        val_data_paths = data_cfg.get("val_data_paths")

        self.logger.info(
            f"Loading preprocessed reward datasets from "
            f"{train_data_paths} and {val_data_paths}"
        )
        camera_keys = self.cfg.actor.model.get("camera_keys", None)
        train_dataset = RewardBinaryDataset(train_data_paths, camera_keys)
        val_dataset = RewardBinaryDataset(val_data_paths, camera_keys)

        # Create distributed samplers
        train_sampler = DistributedSampler(
            train_dataset,
            num_replicas=self._world_size,
            rank=self._rank,
            shuffle=True,
        )

        val_sampler = DistributedSampler(
            val_dataset,
            num_replicas=self._world_size,
            rank=self._rank,
            shuffle=False,
        )

        batch_size = self.cfg.actor.micro_batch_size

        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            sampler=train_sampler,
            num_workers=data_cfg.get("num_workers", 4),
            pin_memory=True,
            drop_last=True,
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            sampler=val_sampler,
            num_workers=data_cfg.get("num_workers", 4),
            pin_memory=True,
            drop_last=False,
        )

        if len(train_loader) == 0:
            raise ValueError(
                f"The reward training split has {len(train_dataset)} samples, "
                f"which gives each of the {self._world_size} ranks fewer than "
                f"micro_batch_size ({batch_size}) samples, so training has no "
                "batch. Use a larger split or a smaller actor.micro_batch_size."
            )
        if self.cfg.runner.val_check_interval > 0 and len(val_dataset) == 0:
            raise ValueError(
                "The reward validation split is empty, so validation has no data "
                "and no best checkpoint can be selected. Regenerate the splits "
                "with examples/reward/preprocess_reward_dataset.py, or set "
                "runner.val_check_interval to -1 to train without validation."
            )

        self.logger.info(
            f"Created dataloaders: {len(train_dataset)} train, {len(val_dataset)} val"
        )

        return train_loader, val_loader

    @Worker.timer("run_training")
    def run_training(self) -> dict[str, float]:
        """Run one training iteration with gradient accumulation."""
        self.model.train()

        metrics = {}

        for idx in range(self.gradient_accumulation):
            backward_ctx = self.before_micro_batch(
                self.model,
                is_last_micro_batch=(idx + 1) == self.gradient_accumulation,
            )

            # Get batch (image, label)
            try:
                images, labels = next(self.data_iter)
            except StopIteration:
                self.data_iter = iter(self.data_loader)
                images, labels = next(self.data_iter)

            # images are (B, C, H, W), or (B, V, H, W, 3) with camera_keys.
            images = images.to(self.device)
            labels = labels.to(self.device)

            with self.amp_context:
                # Forward pass - loss computed inside model
                outputs = self.model(images, labels)
                loss = outputs["loss"]

            loss = loss / self.gradient_accumulation
            with backward_ctx:
                self.grad_scaler.scale(loss).backward()

            # Accumulate metrics
            append_to_dict(
                metrics,
                {
                    "loss": outputs["loss"].item(),
                    "accuracy": outputs["accuracy"].item(),
                    "probabilities_mean": outputs["probabilities"].mean().item(),
                },
            )

        grad_norm, lr_list = self.optimizer_step()
        self.optimizer.zero_grad(set_to_none=True)

        # Collect stats
        lr_value = (
            lr_list[0] if len(lr_list) > 0 else self.optimizer.param_groups[0]["lr"]
        )
        grad_norm_value = (
            float(grad_norm) if isinstance(grad_norm, torch.Tensor) else grad_norm
        )
        append_to_dict(
            metrics,
            {
                "learning_rate": lr_value,
                "grad_norm": grad_norm_value,
            },
        )

        self.lr_scheduler.step()

        clear_memory()
        train_metrics = {key: np.mean(value) for key, value in metrics.items()}
        train_metrics = all_reduce_dict(
            train_metrics, op=torch.distributed.ReduceOp.AVG
        )

        return train_metrics

    @Worker.timer("run_eval")
    def run_eval(self) -> dict[str, float]:
        """Run validation over the entire validation set."""
        self.model.eval()
        metrics = {}

        with torch.no_grad():
            for images, labels in self.val_loader:
                images = images.to(self.device)
                labels = labels.to(self.device)
                with self.amp_context:
                    outputs = self.model(images, labels)

                append_to_dict(
                    metrics,
                    {
                        "val_loss": outputs["loss"].item(),
                        "val_accuracy": outputs["accuracy"].item(),
                        "val_probabilities_mean": outputs["probabilities"]
                        .mean()
                        .item(),
                    },
                )

        val_metrics = {key: np.mean(value) for key, value in metrics.items()}
        val_metrics = all_reduce_dict(val_metrics, op=torch.distributed.ReduceOp.AVG)

        return val_metrics

    def get_max_steps_per_epoch(self):
        return max(1, len(self.data_loader) // self.gradient_accumulation)
