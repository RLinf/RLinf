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


import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from omegaconf import DictConfig, OmegaConf
from torch.distributed.tensor import DTensor

from rlinf.algorithms.qam import qam_update
from rlinf.data.datasets.ogbench import OGBenchDataset
from rlinf.models import get_model
from rlinf.scheduler import Worker
from rlinf.utils.utils import collect_param_names_need_sync
from rlinf.workers.actor.embodied_fsdp_actor_worker import EmbodiedFSDPActor


class _TargetEMA:
    """Route online parameter slices to the ranks that own the matching targets."""

    def __init__(self, pairs, group, device):
        self.group = group
        self.device = device
        rank = dist.get_rank(self.group)
        world_size = dist.get_world_size(self.group)
        self.pairs = pairs
        self.local = []
        self.send = [[] for _ in range(world_size)]
        self.recv = [[] for _ in range(world_size)]

        # FSDP1 can split the online and target parameters at different offsets.
        # Exchange their sizes once. DTensors shard each pair identically.
        sizes = torch.tensor(
            [[self._flat(p).numel() for p in pair] for pair in pairs], device=device
        )
        all_sizes = [torch.empty_like(sizes) for _ in range(world_size)]
        dist.all_gather(all_sizes, sizes, group=self.group)
        counts = torch.stack(all_sizes).cpu()
        offsets = counts.cumsum(0) - counts
        for i, (source, target) in enumerate(pairs):
            if torch.equal(counts[:, i, 0], counts[:, i, 1]):
                self.local.append((source, target))
                continue
            for peer in range(world_size):
                for src, dst, plan, column in (
                    (rank, peer, self.send, 0),
                    (peer, rank, self.recv, 1),
                ):
                    start = max(int(offsets[src, i, 0]), int(offsets[dst, i, 1]))
                    end = min(
                        int(offsets[src, i, 0] + counts[src, i, 0]),
                        int(offsets[dst, i, 1] + counts[dst, i, 1]),
                    )
                    if start < end:
                        offset = start - int(offsets[(src, dst)[column], i, column])
                        plan[peer].append((pairs[i][column], offset, end - start))
        self.send_sizes = [sum(n for _, _, n in peer) for peer in self.send]
        self.recv_sizes = [sum(n for _, _, n in peer) for peer in self.recv]
        self.needs_exchange = not torch.equal(counts[:, :, 0], counts[:, :, 1])

    @staticmethod
    def _flat(param):
        local = param.to_local() if isinstance(param, DTensor) else param
        return local.view(-1)

    @torch.no_grad()
    def update(self, tau):
        for source, target in self.local:
            self._flat(target).mul_(1 - tau).add_(self._flat(source), alpha=tau)
        if not self.needs_exchange:
            return
        slices = [
            self._flat(param).narrow(0, offset, size)
            for peer in self.send
            for param, offset, size in peer
        ]
        template = self._flat(self.pairs[0][0])
        outgoing = torch.cat(slices) if slices else template.new_empty(0)
        # CPU-offloaded shards still use the actor mesh device for collectives.
        outgoing = outgoing.to(self.device)
        incoming = outgoing.new_empty(sum(self.recv_sizes))
        dist.all_to_all_single(
            incoming, outgoing, self.recv_sizes, self.send_sizes, group=self.group
        )
        incoming = incoming.to(template.device)
        pos = 0
        for peer in self.recv:
            for param, offset, size in peer:
                target = self._flat(param).narrow(0, offset, size)
                target.mul_(1 - tau).add_(incoming.narrow(0, pos, size), alpha=tau)
                pos += size


class QAMPolicyWorker(EmbodiedFSDPActor):
    """Train QAM with native or FSDP model execution.

    actor.use_fsdp_wrap selects the execution mode. Both modes use the
    same worker, checkpoint interface, and rollout weight synchronizer.
    """

    def __init__(self, cfg: DictConfig):
        super().__init__(cfg)
        self.global_step = 0
        self.seed = int(cfg.actor.seed)
        self._use_fsdp_wrap = bool(cfg.actor.get("use_fsdp_wrap", False))
        self.batch_size = None
        self.dataset = None
        self.generator = None

    def init_worker(self):
        if not self._use_fsdp_wrap and self._world_size != 1:
            raise ValueError(
                "QAM native execution requires one actor rank. Set "
                "actor.use_fsdp_wrap=true for multi-rank training."
            )

        global_batch_size = int(self.cfg.actor.global_batch_size)
        self.batch_size = global_batch_size // self._world_size
        if int(self.cfg.actor.micro_batch_size) != self.batch_size:
            raise ValueError(
                "actor.micro_batch_size must equal the per-rank QAM batch size, "
                f"got {self.cfg.actor.micro_batch_size}, expected {self.batch_size}."
            )

        rank_seed = self.seed + self._rank
        np.random.seed(rank_seed)
        self.generator = torch.Generator(device=self.device).manual_seed(rank_seed)

        def load_dataset():
            return OGBenchDataset.from_task(
                self.cfg.data.task_name, rank_seed, self.cfg.data.get("dataset_dir")
            )

        if self._world_size == 1:
            self.dataset = load_dataset()
        else:
            # The actor rendezvous creates WORLD with all actor ranks. The FSDP
            # gradient group can span only one dimension of a hybrid mesh.
            if (
                dist.get_world_size() != self._world_size
                or dist.get_rank() != self._rank
            ):
                raise RuntimeError(
                    "QAM dataset preparation requires the full actor group"
                )
            status = [None]
            if self._rank == 0:
                try:
                    self.dataset = load_dataset()
                except Exception as exc:
                    status[0] = f"{type(exc).__name__}: {exc}"
            dist.broadcast_object_list(status, src=0)
            if status[0] is not None:
                raise RuntimeError(
                    f"OGBench dataset preparation failed on actor rank 0: {status[0]}"
                )
            if self._rank != 0:
                self.dataset = load_dataset()

        model_cfg = self.cfg.actor.model
        obs_dim = self.dataset.data["observations"].shape[-1]
        action_dim = self.dataset.data["actions"].shape[-1]
        if int(model_cfg.obs_dim) != obs_dim or int(model_cfg.action_dim) != action_dim:
            raise ValueError(
                f"QAM model dimensions ({model_cfg.obs_dim}, {model_cfg.action_dim}) "
                f"do not match OGBench data ({obs_dim}, {action_dim})."
            )

        torch.manual_seed(self.seed)
        module = get_model(model_cfg).to(self.device)
        torch.manual_seed(rank_seed)
        self.param_names_need_sync = collect_param_names_need_sync(module)
        if self._use_fsdp_wrap:
            self.model = self._strategy.wrap_model(
                model=module,
                device_mesh=self._device_mesh,
            )
            pairs = [
                (online, frozen)
                for source, target in (
                    (module.critic, module.target_critic),
                    (module.actor_slow, module.target_actor_slow),
                )
                for online, frozen in zip(
                    source.parameters(), target.parameters(), strict=True
                )
            ]
            self._target_ema = _TargetEMA(pairs, self._dp_group, self.device)
        else:
            self.model = module
        self.optimizer = torch.optim.Adam(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=float(self.cfg.actor.optim.lr),
            eps=1e-8,
        )
        self.model.train()
        self._qam_module().target_actor_slow.eval()
        self._qam_module().target_critic.eval()
        self.log_info(
            f"QAM seed={self.seed}, rank={self._rank}/{self._world_size}, "
            f"device={self.device}, dataset={self.dataset.size}, "
            f"use_fsdp_wrap={self._use_fsdp_wrap}"
        )
        return {
            "seed": self.seed,
            "rank": self._rank,
            "dataset_size": self.dataset.size,
            "device": str(self.device),
            "use_fsdp_wrap": self._use_fsdp_wrap,
            "pid": os.getpid(),
        }

    def _qam_module(self):
        return getattr(self.model, "module", self.model)

    def _fsdp_loss(self, batch, generator, noise, *, gamma):
        return self.model(
            batch=batch,
            compute_loss=True,
            generator=generator,
            noise=noise,
            gamma=gamma,
        )

    def _fsdp_clip_grad(self):
        return self._strategy.clip_grad_norm_(self.model)

    def _fsdp_update_targets(self):
        self._target_ema.update(float(self._qam_module().cfg.tau))

    def _update(self):
        module = self._qam_module()
        gamma = float(self.cfg.algorithm.gamma)
        batch = self.dataset.sample(
            self.batch_size,
            module.num_action_chunks,
            gamma,
        )
        batch = {
            key: torch.as_tensor(value, device=self.device)
            for key, value in batch.items()
        }
        if self._use_fsdp_wrap:
            return qam_update(
                self.model,
                self.optimizer,
                batch,
                self.generator,
                gamma=gamma,
                loss_fn=self._fsdp_loss,
                target_update=self._fsdp_update_targets,
                clip_grad=self._fsdp_clip_grad,
            )
        return qam_update(
            self.model,
            self.optimizer,
            batch,
            self.generator,
            gamma=gamma,
            max_grad_norm=self.cfg.actor.optim.clip_grad,
        )

    @Worker.timer("run_training")
    def run_training(self):
        stop = min(
            self.global_step + int(self.cfg.runner.local_update_steps),
            int(self.cfg.runner.max_epochs),
        )
        if (max_steps := int(self.cfg.runner.get("max_steps", -1))) >= 0:
            stop = min(stop, max_steps)
        for interval in (
            self.cfg.runner.val_check_interval,
            self.cfg.runner.save_interval,
        ):
            if interval > 0:
                stop = min(stop, (self.global_step // interval + 1) * interval)
        sums, count = {}, 0
        for step in range(self.global_step + 1, stop + 1):
            info = self._update()
            count += 1
            for key, value in info.items():
                sums[key] = sums.get(key, 0) + value
            self.global_step = step
        metrics = (
            {key: float(value / count) for key, value in sums.items()} if count else {}
        )
        if not all(np.isfinite(value) for value in metrics.values()):
            raise FloatingPointError(f"Non-finite QAM metrics: {metrics}")
        return {**metrics, "__global_step": self.global_step}

    def set_global_step(self, step):
        self.global_step = int(step)

    def get_rollout_policy_step(self) -> int:
        return int(self.global_step)

    def get_rollout_state_dict(self):
        if self._use_fsdp_wrap:
            return self.get_model_state_dict(
                cpu_offload=False,
                full_state_dict=False,
            )
        return {key: value.detach() for key, value in self.model.state_dict().items()}

    def save_checkpoint(self, path, global_step):
        if int(global_step) != self.global_step:
            raise ValueError("Checkpoint step must match worker step")
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        state_payload = {
            "generator": self.generator.get_state(),
            "replay": self.dataset.state_dict(),
            "step": self.global_step,
            "seed": self.seed,
            "rank": self._rank,
            "world_size": self._world_size,
            "config": OmegaConf.to_container(self.cfg, resolve=True),
        }
        if self._use_fsdp_wrap:
            self._strategy.save_checkpoint(
                model=self.model,
                optimizers=[self.optimizer],
                lr_schedulers=[],
                save_path=str(path / "qam_model"),
                save_full_model_weights=False,
                checkpoint_format="local_shard",
            )
            target = path / f"state_rank_{self._rank}.pt"
        else:
            state_payload.update(
                {
                    "model": {
                        key: value.detach().cpu()
                        for key, value in self.model.state_dict().items()
                    },
                    "optimizer": self.optimizer.state_dict(),
                }
            )
            target = path / f"seed_{self.seed}.pt"
        temp = target.with_suffix(".tmp")
        torch.save(state_payload, temp)
        temp.replace(target)
        return str(path)

    def load_checkpoint(self, path):
        path = Path(path)
        fsdp_path = path / "qam_model"
        mode = "FSDP" if self._use_fsdp_wrap else "native"
        metadata = path / (
            f"state_rank_{self._rank}.pt"
            if self._use_fsdp_wrap
            else f"seed_{self.seed}.pt"
        )
        shard_dir = fsdp_path / "local_shard_checkpoint"
        required = [metadata]
        if self._use_fsdp_wrap:
            required.append(shard_dir / f"checkpoint_rank_{self._rank}.pt")
        error = None
        try:
            missing = [str(file) for file in required if not file.is_file()]
            if missing:
                raise FileNotFoundError(", ".join(missing))
            state = torch.load(metadata, map_location="cpu", weights_only=False)
            if state["seed"] != self.seed:
                raise ValueError(
                    f"{metadata}: expected seed {self.seed}, found {state['seed']}"
                )
            if "world_size" in state:
                if state["world_size"] != self._world_size:
                    raise ValueError(
                        f"{metadata}: expected actor world size {self._world_size}, "
                        f"found {state['world_size']}"
                    )
            elif self._use_fsdp_wrap:
                # Legacy FSDP checkpoints have one metadata file and one shard per rank.
                ranks = range(self._world_size)
                metadata_files = {file.name for file in path.glob("state_rank_*.pt")}
                shard_files = {
                    file.name for file in shard_dir.glob("checkpoint_rank_*.pt")
                }
                if metadata_files != {
                    f"state_rank_{rank}.pt" for rank in ranks
                } or shard_files != {f"checkpoint_rank_{rank}.pt" for rank in ranks}:
                    raise ValueError(
                        f"{path}: legacy FSDP checkpoint does not contain "
                        f"exactly the metadata and shards for {self._world_size} actor ranks"
                    )
        except Exception as exc:
            error = f"rank {self._rank}: {type(exc).__name__}: {exc}"
        errors = [error]
        if self._world_size > 1:
            errors = [None] * self._world_size
            dist.all_gather_object(errors, error)
        if any(errors):
            raise RuntimeError(
                f"Invalid {mode} checkpoint at {path}: "
                + "; ".join(filter(None, errors))
            )
        if self._use_fsdp_wrap:
            self._strategy.load_checkpoint(
                model=self.model,
                optimizers=[self.optimizer],
                lr_schedulers=[],
                load_path=str(fsdp_path),
                checkpoint_format="local_shard",
            )
        else:
            self.model.load_state_dict(state["model"], strict=True)
            self.optimizer.load_state_dict(state["optimizer"])
        self.generator.set_state(state["generator"].cpu())
        self.dataset.load_state_dict(state["replay"])
        self.global_step = int(state["step"])
        return self.global_step
