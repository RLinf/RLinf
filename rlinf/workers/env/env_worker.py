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

import asyncio
import contextlib
import copy
import inspect
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any, Literal, cast, get_args

import numpy as np
import torch
from omegaconf import DictConfig, ListConfig, OmegaConf, open_dict

from rlinf.algorithms.prefix_off_policy.config import (
    is_gate_trace_enabled,
    is_prefix_off_policy_loss,
)
from rlinf.data.schema.embodied_types import (
    ActionPayload,
    EnvOutput,
    EnvPart,
    EnvTransition,
    PolicyInput,
    TrajectoryKey,
    TrajectorySource,
)
from rlinf.envs import ActionContext, EnvClient, ShardConfig, SyncEnvClient
from rlinf.envs.layout import EnvAssignment, EnvLayout
from rlinf.envs.policy_obs import PolicyObsSpec
from rlinf.envs.utils import get_env_attr, get_rollout_info_receiver
from rlinf.scheduler import Channel, Cluster, Worker, merge_batches
from rlinf.scheduler.transport.codec import CompressionCodec
from rlinf.utils.env_helpers import HistoryManager, SmoothInterveneController
from rlinf.utils.logging import get_logger
from rlinf.utils.nested_dict_process import (
    clone_nested_to_cpu,
    update_nested_cfg,
)
from rlinf.utils.obs_compression import compress_obs, is_compression_enabled
from rlinf.utils.placement import EmbodiedComponentPlacement


class EmbodiedEnvCore:
    """Pure-Python embodied environment orchestration core.

    Manages train/eval layouts, action preparation, policy-input and transition
    construction, observation compression, smooth intervention, and session
    proxy loops without requiring Ray or accelerator initialization.
    """

    def __init__(
        self,
        cfg: DictConfig,
        *,
        rank: int = 0,
        world_size: int = 1,
        cluster_node_rank: int = 0,
        group_name: str = "EnvGroup",
        placement: Any = None,
        logger: Any = None,
        torch_platform: Any = None,
        torch_device_type: str = "cpu",
        worker_info: Any = None,
    ):
        self.cfg = cfg
        self._rank = int(rank)
        self._world_size = int(world_size)
        self._cluster_node_rank = int(cluster_node_rank)
        self._group_name = str(group_name)
        self._logger = logger if logger is not None else get_logger()
        self._torch_platform = torch_platform
        self._torch_device_type = torch_device_type
        self._worker_info = worker_info
        self._timer_metrics: dict[str, Any] = {}

        self._session_proxy = None
        self._pending_proxy_tasks: dict[tuple[str, int], asyncio.Task] = {}
        self._pending_proxy_commits: list[asyncio.Task] = []
        self._active_proxy_eval_tasks: dict[int, asyncio.Task] = {}
        self.train_video_cnt = 0
        self.eval_video_cnt = 0
        self.should_stop = False
        self._interact_task: asyncio.Task | None = None
        self._interact_future: asyncio.Future | None = None
        self._eval_future: asyncio.Future | None = None

        self.env_list: list[Any] = []
        self.eval_env_list: list[Any] = []
        self._root_env_clients: list[SyncEnvClient] = []

        self.last_obs_list: list[Any] = []
        self.last_intervened_info_list: list[Any] = []
        self._prefetched_train_bootstrap: list[EnvOutput] | None = None
        self._trajectory_step = 0
        self._component_placement = placement

        runner_cfg = cfg.get("runner", {}) if cfg is not None else {}
        rollout_cfg = cfg.get("rollout", {}) if cfg is not None else {}
        actor_cfg = cfg.get("actor", {}) if cfg is not None else {}
        env_cfg = cfg.get("env", {}) if cfg is not None else {}
        reward_cfg = cfg.get("reward", {}) if cfg is not None else {}

        self.collect_transitions = bool(rollout_cfg.get("collect_transitions", False))
        self.collect_prev_infos = bool(rollout_cfg.get("collect_prev_infos", True))
        self.collect_final_values = bool(rollout_cfg.get("collect_final_values", True))
        self.stage_num = int(rollout_cfg.get("pipeline_stage_num", 1))
        loss_type = OmegaConf.select(self.cfg, "algorithm.loss_type", default="")
        self.enable_prefix = is_prefix_off_policy_loss(loss_type) or loss_type in {
            "rlt_ac",
            "rlt_td3",
        }
        # Env-declared diagnostics ride the trajectory only for a trace consumer.
        self.export_trajectory_infos = self.enable_prefix and is_gate_trace_enabled(
            self.cfg
        )
        self.use_training_pipeline = bool(
            runner_cfg.get("use_training_pipeline", False)
        )
        # Optional lossless compression of image observations before they are
        # sent to the rollout workers. Disabled unless `env.obs_compression`
        # is present and `enable: true`. Compression runs inside a custom
        # `split_fn` (see `_split_and_compress_obs`) so it happens *after* the
        # channel splits the batch across ranks, keeping the scheduler's
        # batch-size inference and splitting operating on plain tensors.
        self.obs_compression_cfg = OmegaConf.select(
            self.cfg, "env.obs_compression", default=None
        )
        if is_compression_enabled(self.obs_compression_cfg):
            self._obs_split_fn = self._split_and_compress_obs
            self._policy_input_split_fn = self._split_and_compress_policy_input
        else:
            self._obs_split_fn = None
            self._policy_input_split_fn = PolicyInput.split

        self.reward_mode = reward_cfg.get("reward_mode", "per_step")
        self.history_reward_assign = bool(
            reward_cfg.get("history_reward_assign", False)
        )
        self.use_reward_model = bool(reward_cfg.get("use_reward_model", False))
        self.use_realworld_reward = bool(reward_cfg.get("standalone_realworld", False))
        self.use_external_reward_model = (
            self.use_reward_model and not self.use_realworld_reward
        )
        self.env_infos_reward_keys = ("success", "episode", "final_info", "_final_info")
        if self.use_external_reward_model:
            self.reward_weight = reward_cfg.get("reward_weight", 1.0)
            self.env_reward_weight = reward_cfg.get("env_reward_weight", 0.0)

        # Env configurations
        self.only_eval = bool(runner_cfg.get("only_eval", False))
        if self.only_eval:
            self.model_cfg = rollout_cfg.get("model", OmegaConf.create({}))
        elif actor_cfg and actor_cfg.get("model", None) is not None:
            self.model_cfg = actor_cfg.model
        else:
            self.model_cfg = rollout_cfg.get("model", OmegaConf.create({}))
        train_env_cfg = env_cfg.get("train", None)
        eval_env_cfg = env_cfg.get("eval", None)
        self.enable_train = not self.only_eval and train_env_cfg is not None
        self.enable_eval = (
            runner_cfg.get("val_check_interval", -1) > 0
            or self.only_eval
            or eval_env_cfg is not None
        )
        # The assignment holds the env this rank runs, including its loop.
        self.train_assignment: EnvAssignment | None = (
            EnvLayout(train_env_cfg, self._world_size, "env.train").assign(self._rank)
            if self.enable_train
            else None
        )
        self.eval_assignment: EnvAssignment | None = (
            EnvLayout(eval_env_cfg, self._world_size, "env.eval").assign(self._rank)
            if self.enable_eval and eval_env_cfg is not None
            else None
        )
        self.rollout_epoch = (
            int(self.train_assignment.cfg.get("rollout_epoch", 1))
            if self.train_assignment is not None
            else 1
        )
        self.eval_rollout_epoch = (
            int(self.eval_assignment.cfg.get("rollout_epoch", 1))
            if self.eval_assignment is not None
            else 1
        )
        self._train_policy_obs_spec = PolicyObsSpec.from_cfg(train_env_cfg)
        self._eval_policy_obs_spec = PolicyObsSpec.from_cfg(eval_env_cfg)
        self.train_enable_offload = (
            bool(self.train_assignment.cfg.get("enable_offload", False))
            if self.train_assignment is not None
            else False
        )
        self.eval_enable_offload = (
            bool(self.eval_assignment.cfg.get("enable_offload", False))
            if self.eval_assignment is not None
            else False
        )
        if self.enable_train:
            self.enable_online_lerobot = bool(
                OmegaConf.select(
                    self.cfg,
                    "algorithm.dagger.online_lerobot.enabled",
                    default=False,
                )
            )
            train_total = int(train_env_cfg.get("total_num_envs", 0))
            self.train_num_envs_per_stage = (
                train_total // self._world_size // self.stage_num
            )
            self.train_batch_size = train_total // self.stage_num
        else:
            self.enable_online_lerobot = False
            self.train_num_envs_per_stage = 0
            self.train_batch_size = 0
        if self.enable_eval and eval_env_cfg is not None:
            eval_total = int(eval_env_cfg.get("total_num_envs", 0))
            self.eval_num_envs_per_stage = (
                eval_total // self._world_size // self.stage_num
            )
            self.eval_batch_size = eval_total // self.stage_num
        else:
            self.eval_num_envs_per_stage = 0
            self.eval_batch_size = 0
        num_action_chunks = (
            int(self.model_cfg.get("num_action_chunks", 0))
            if self.model_cfg is not None
            else 0
        )
        self.n_train_chunk_steps = 0
        if self.enable_train and num_action_chunks > 0:
            max_steps = int(
                self.train_assignment.cfg.get("max_steps_per_rollout_epoch", 0)
            )
            self.n_train_chunk_steps = max_steps // num_action_chunks
        self.n_eval_chunk_steps = 0
        if (
            self.enable_eval
            and self.eval_assignment is not None
            and num_action_chunks > 0
        ):
            max_eval_steps = int(
                self.eval_assignment.cfg.get("max_steps_per_rollout_epoch", 0)
            )
            self.n_eval_chunk_steps = max_eval_steps // num_action_chunks
        self.train_prev_done: list[torch.Tensor] = (
            [
                torch.zeros(self.train_num_envs_per_stage, dtype=torch.bool)
                for _ in range(self.stage_num)
            ]
            if self.enable_train
            else []
        )
        self.eval_prev_done: list[torch.Tensor] = (
            [
                torch.zeros(self.eval_num_envs_per_stage, dtype=torch.bool)
                for _ in range(self.stage_num)
            ]
            if self.enable_eval
            else []
        )
        self.env_decoupled_mode = bool(runner_cfg.get("enable_decoupled_mode", False))

        self.smooth_intervene = SmoothInterveneController.from_cfg(
            self.cfg,
            stage_num=self.stage_num,
            enable_train=self.enable_train,
            train_num_envs_per_stage=self.train_num_envs_per_stage,
        )
        if self.smooth_intervene.enabled and self.env_decoupled_mode:
            raise ValueError("smooth_intervene does not support decoupled env mode")
        # Actions a stage sent with its request, run without waiting for a reply.
        self._supplied_actions: dict[int, torch.Tensor] = {}

        if self.env_decoupled_mode:
            # Init the batch_router for env decoupled mode
            # The batch_router is a dictionary that maps the tag to the list of batch_index.
            self.batch_router: dict[str, Any] = {}
            if self._component_placement is not None:
                assert self._component_placement.get_world_size(
                    "env"
                ) >= self._component_placement.get_world_size("rollout"), (
                    "the world size of env must be greater than the world size of rollout in env_decoupled_mode"
                )

    @property
    def worker_info(self) -> Any:
        return self._worker_info

    @property
    def torch_platform(self) -> Any:
        return self._torch_platform

    @property
    def torch_device_type(self) -> str:
        return self._torch_device_type

    def log_info(self, msg: str) -> None:
        self._logger.info(msg)

    def worker_timer(self, *args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        return contextlib.nullcontext()

    def set_global_step(self, global_step: int) -> None:
        """Set the trajectory step used to correlate distributed events."""
        self._trajectory_step = global_step

    def init_worker(self):
        # This is a barrier to ensure all envs' initial setup upon import is done
        # Essential for RealWorld env to ensure initial ROS node setup is done
        self.broadcast(
            True,
            groups=[(self._group_name, list(range(self._world_size)))],
        )

        self.update_env_cfg()

        if self.enable_train:
            self.env_list = self._setup_env_and_wrappers(
                self.train_assignment,
                num_envs_per_stage=self.train_num_envs_per_stage,
                insert_delay=True,
                split="train",
            )
            if self.train_enable_offload:
                assert all(
                    callable(get_env_attr(env, "offload")) for env in self.env_list
                ), "train envs must have an offload method to enable offload!"

        if self.enable_eval:
            self.eval_env_list = self._setup_env_and_wrappers(
                self.eval_assignment,
                num_envs_per_stage=self.eval_num_envs_per_stage,
                insert_delay=False,
                split="eval",
            )
            if self.eval_enable_offload:
                assert all(
                    callable(get_env_attr(env, "offload")) for env in self.eval_env_list
                ), "eval envs must have an offload method to enable offload!"

        if OmegaConf.select(self.cfg, "rollout.routing_gate.enable", default=False):
            for env in (*self.env_list, *self.eval_env_list):
                get_rollout_info_receiver(env)

        if self.enable_train:
            if self.reward_mode == "history_buffer":
                self.train_history_managers = [
                    HistoryManager(self.cfg.reward, self.train_num_envs_per_stage)
                    for _ in range(self.stage_num)
                ]
                self.history_lengths = [{} for _ in range(self.stage_num)]

        self._init_env()

    def update_env_cfg(self):
        for assignment in (self.train_assignment, self.eval_assignment):
            if assignment is None:
                continue
            self._apply_rank_override_cfg(assignment)
            self._inject_realworld_reward_cfg(assignment.cfg)

    @staticmethod
    def _apply_rank_override_cfg(assignment: EnvAssignment) -> None:
        """Merge this rank's ``override_cfgs`` entry into the env's ``override_cfg``.

        ``override_cfgs`` lists one entry per worker hosting the env, indexed by
        the worker's rank among those hosts.
        """
        env_cfg = assignment.cfg
        override_cfgs = env_cfg.get("override_cfgs", None)
        if override_cfgs is None:
            return
        assert len(override_cfgs) > assignment.rank, (
            f"override_cfgs lists {len(override_cfgs)} entries, but the env is "
            f"hosted by {assignment.world_size} workers and this is worker "
            f"{assignment.rank}."
        )
        shared_override_cfg = env_cfg.get("override_cfg", None)
        base_cfg = update_nested_cfg(
            {},
            OmegaConf.to_container(shared_override_cfg, resolve=True)
            if shared_override_cfg is not None
            else {},
        )
        base_cfg = update_nested_cfg(
            base_cfg,
            OmegaConf.to_container(override_cfgs[assignment.rank], resolve=True).copy(),
        )
        setattr(env_cfg, "override_cfg", OmegaConf.create(base_cfg))

    def _inject_realworld_reward_cfg(self, env_cfg: DictConfig):
        if not (self.use_reward_model and self.use_realworld_reward):
            return
        from rlinf.envs import EnvRegistry

        env_dir = str(self._env_option(env_cfg, "dir", ".rlinf"))
        if not EnvRegistry.get(env_cfg.env_type, env_dir=env_dir).physical:
            return

        reward_placements = self._component_placement.get_strategy(
            "reward"
        ).get_placement(Cluster())
        assert len(reward_placements) > 0, (
            "Reward placement must contain at least one worker."
        )
        reward_placement = reward_placements[0]
        reward_hardware_ranks = self._component_placement.get_hardware_ranks("reward")
        assert len(reward_hardware_ranks) > 0, (
            "Reward placement must contain at least one hardware rank."
        )

        override_cfg = OmegaConf.to_container(
            env_cfg.get("override_cfg", {}), resolve=True
        )
        override_cfg["use_reward_model"] = True
        override_cfg["reward_worker_cfg"] = OmegaConf.to_container(
            self.cfg.reward, resolve=True
        )
        override_cfg["reward_worker_hardware_rank"] = reward_hardware_ranks[0]
        override_cfg["reward_worker_node_rank"] = reward_placement.cluster_node_rank
        override_cfg["reward_worker_node_group"] = reward_placement.node_group_label
        override_cfg["reward_image_key"] = env_cfg.main_image_key
        setattr(env_cfg, "override_cfg", OmegaConf.create(override_cfg))

    @staticmethod
    def _reset_env_start(env: Any) -> tuple[Any, Any]:
        """Reset ``env`` at episode start, forwarding ``is_start=True`` to clients."""
        if isinstance(env, SyncEnvClient):
            return env.reset(is_start=True)
        env.is_start = True
        return env.reset()

    @staticmethod
    def _close_env_safely(env: Any) -> None:
        if isinstance(env, SyncEnvClient):
            with contextlib.suppress(Exception):
                env.close()
            return
        close_fn = get_env_attr(env, "close")
        if callable(close_fn):
            with contextlib.suppress(Exception):
                close_fn()

    def _env_option(self, env_cfg: DictConfig, key: str, default: Any = None) -> Any:
        """Read an env-level option, falling back to top-level ``cfg.env``."""
        val = env_cfg.get(key, None)
        if val not in (None, ""):
            return val
        top = self.cfg.env.get(key, None)
        return top if top not in (None, "") else default

    def _worker_device(self) -> torch.device | None:
        if self.torch_platform is not None and self.torch_platform.is_available():
            return torch.device(
                f"{self.torch_device_type}:{int(self.torch_platform.current_device())}"
            )
        return None

    def _select_remote_stage_indices(
        self,
        discovered_envs: Sequence[Mapping[str, Any]],
        *,
        endpoint: str,
        assignment: EnvAssignment,
    ) -> list[int]:
        expected_total_stages = assignment.world_size * self.stage_num
        base_seed_offset = assignment.rank * self.stage_num
        if len(discovered_envs) >= expected_total_stages:
            env_indices = [base_seed_offset + s for s in range(self.stage_num)]
        elif len(discovered_envs) >= self.stage_num and assignment.rank == 0:
            env_indices = list(range(self.stage_num))
        else:
            raise ValueError(
                f"Resident EnvServer at {endpoint!r} exposes {len(discovered_envs)} "
                f"hosted env instance(s), but rank {assignment.rank} needs indices "
                f"[{base_seed_offset}, {base_seed_offset + self.stage_num})."
            )

        for stage_id, global_idx in enumerate(env_indices):
            env_meta = discovered_envs[global_idx]
            expected_seed = base_seed_offset + stage_id
            if (
                "seed_offset" in env_meta
                and int(env_meta["seed_offset"]) != expected_seed
            ):
                raise ValueError(
                    f"Shard seed_offset mismatch on env index {global_idx} at {endpoint!r}: "
                    f"expected {expected_seed}, got {env_meta['seed_offset']}."
                )
            if (
                "total_num_processes" in env_meta
                and int(env_meta["total_num_processes"]) != expected_total_stages
            ):
                raise ValueError(
                    f"Shard total_num_processes mismatch on env index {global_idx} at {endpoint!r}: "
                    f"expected {expected_total_stages}, got {env_meta['total_num_processes']}."
                )
        return env_indices

    def _connect_remote_endpoints(
        self,
        endpoint: Any,
        *,
        env_cfg: DictConfig,
        assignment: EnvAssignment,
        compression: CompressionCodec,
        worker_device: torch.device | None,
        cleanup_stack: contextlib.ExitStack,
    ) -> tuple[list[SyncEnvClient], list[SyncEnvClient]]:
        if isinstance(endpoint, str):
            root = EnvClient(
                endpoint,
                compression=compression,
                device=worker_device,
            ).sync()
            cleanup_stack.callback(self._close_env_safely, root)
            root.connect(expected_env_name=str(env_cfg.env_type))
            env_indices = self._select_remote_stage_indices(
                root.envs, endpoint=endpoint, assignment=assignment
            )
            return [root[idx] for idx in env_indices], [root]

        if not isinstance(endpoint, (list, tuple, ListConfig)):
            raise ValueError(
                f"Expected HTTP URL string or list for endpoint, got {endpoint!r}."
            )

        expected_total_stages = assignment.world_size * self.stage_num
        base_seed_offset = assignment.rank * self.stage_num
        ep_list = [str(u) for u in endpoint]
        if len(ep_list) == expected_total_stages:
            rank_eps = ep_list[base_seed_offset : base_seed_offset + self.stage_num]
        elif len(ep_list) == self.stage_num:
            rank_eps = ep_list
        else:
            raise ValueError(
                f"Expected {expected_total_stages} or {self.stage_num} endpoint URLs "
                f"for {env_cfg.env_type!r}, got {len(ep_list)}."
            )

        stage_clients: list[SyncEnvClient] = []
        for stage_id, ep_url in enumerate(rank_eps):
            stage_client = EnvClient(
                ep_url,
                env_index=0,
                compression=compression,
                device=worker_device,
            ).sync()
            cleanup_stack.callback(self._close_env_safely, stage_client)
            stage_client.connect(
                expected_env_name=str(env_cfg.env_type),
                expected_seed_offset=base_seed_offset + stage_id,
                expected_total_num_processes=expected_total_stages,
            )
            stage_clients.append(stage_client)
        return stage_clients, stage_clients

    @staticmethod
    def resolve_local_env_cfg(cfg: DictConfig, assignment_cfg: Any) -> Any:
        """Return ``assignment_cfg`` with top-level ``env.process`` inherited when unset."""
        top_process = cfg.env.get("process", None)
        if top_process is not None and assignment_cfg.get("process", None) is None:
            env_cfg = copy.deepcopy(assignment_cfg)
            if OmegaConf.is_config(env_cfg):
                with open_dict(env_cfg):
                    env_cfg["process"] = copy.deepcopy(top_process)
            else:
                env_cfg["process"] = copy.deepcopy(top_process)
            return env_cfg
        return assignment_cfg

    def _launch_local_env(
        self,
        *,
        assignment: EnvAssignment,
        num_envs_per_stage: int,
        insert_delay: bool,
        split: Literal["train", "eval"],
        compression: CompressionCodec,
        worker_device: torch.device | None,
        cleanup_stack: contextlib.ExitStack,
    ) -> tuple[list[SyncEnvClient], list[SyncEnvClient]]:
        from rlinf.envs.sandbox import SandboxRegistry
        from rlinf.envs.wrappers import build_wrappers_from_cfg

        env_cfg = self.resolve_local_env_cfg(self.cfg, assignment.cfg)

        env_path = (
            f"env.{split}.{EnvLayout.ENVS_KEY}.{assignment.name}"
            if assignment.name is not None
            else f"env.{split}"
        )
        sandboxes = SandboxRegistry.parse_named_configs(self.cfg.get("sandboxes", None))
        sandbox_override = SandboxRegistry.resolve_named_ref(
            self._env_option(env_cfg, "sandbox"), sandboxes, path=env_path
        )
        stage_num_envs: int | list[int] = (
            [num_envs_per_stage] * self.stage_num
            if self.stage_num > 1
            else num_envs_per_stage
        )
        wrappers = build_wrappers_from_cfg(
            env_cfg,
            delay_sampler=(
                self.cfg.env.delay_sampler
                if insert_delay and self.cfg.env.get("delay_sampler", None)
                else None
            ),
            video_sub_dir=assignment.name,
            rank=self._rank,
        )
        root = EnvClient.launch(
            str(env_cfg.env_type),
            num_envs=stage_num_envs,
            dir=str(self._env_option(env_cfg, "dir", ".rlinf")),
            python=self._env_option(env_cfg, "python"),
            sandbox=sandbox_override,
            env_cfg=env_cfg,
            warm_size=int(self._env_option(env_cfg, "warm_size", 0)),
            compression=compression,
            device=worker_device,
            shard=ShardConfig(
                seed_offset=assignment.rank * self.stage_num,
                total_num_processes=assignment.world_size * self.stage_num,
                worker_info=self.worker_info,
                rank=self._rank,
            ),
            wrappers=wrappers,
        ).sync()
        cleanup_stack.callback(self._close_env_safely, root)
        root.connect()
        return [root[s] for s in range(self.stage_num)], [root]

    def _setup_env_and_wrappers(
        self,
        assignment: EnvAssignment,
        num_envs_per_stage: int,
        insert_delay: bool,
        *,
        split: Literal["train", "eval"] = "train",
    ) -> list[SyncEnvClient]:
        env_cfg = assignment.cfg
        raw_compression = str(
            self._env_option(env_cfg, "transport_compression", "none")
        )
        valid_codecs = get_args(CompressionCodec)
        if raw_compression not in valid_codecs:
            raise ValueError(
                f"Expected transport_compression in {valid_codecs}, "
                f"got {raw_compression!r}."
            )
        compression = cast(CompressionCodec, raw_compression)
        endpoint = self._env_option(env_cfg, "endpoint")
        worker_device = self._worker_device()
        if self._root_env_clients is None:
            self._root_env_clients = []

        with contextlib.ExitStack() as cleanup_stack:
            if endpoint is not None:
                env_list, roots = self._connect_remote_endpoints(
                    endpoint,
                    env_cfg=env_cfg,
                    assignment=assignment,
                    compression=compression,
                    worker_device=worker_device,
                    cleanup_stack=cleanup_stack,
                )
            else:
                env_list, roots = self._launch_local_env(
                    assignment=assignment,
                    num_envs_per_stage=num_envs_per_stage,
                    insert_delay=insert_delay,
                    split=split,
                    compression=compression,
                    worker_device=worker_device,
                    cleanup_stack=cleanup_stack,
                )
            cleanup_stack.pop_all()
        self._root_env_clients.extend(roots)
        return env_list

    def _init_env(self):
        for i in range(self.stage_num):
            if self.enable_train:
                if self.train_assignment.cfg.auto_reset:
                    extracted_obs, _ = self.env_list[i].reset()
                    self.last_obs_list.append(extracted_obs)
                    self.last_intervened_info_list.append((None, None))
                if self.train_enable_offload and self.train_assignment.cfg.get(
                    "enable_init_offload", True
                ):
                    get_env_attr(self.env_list[i], "offload")()
            if self.enable_eval:
                if self.eval_enable_offload:
                    get_env_attr(self.eval_env_list[i], "offload")()

    async def _maybe_wait_env_delay(self, stage_id: int) -> None:
        """Wait out the delay ``InsertDelay`` sampled for this stage, if it is on.

        The wrapper only samples the delay; waiting here keeps the emulated sensor
        latency off the event loop so co-scheduled coroutines keep running.
        """
        env = self.env_list[stage_id]
        if isinstance(env, SyncEnvClient):
            if "wait_delay" in env.methods:
                await asyncio.to_thread(env.wait_delay)
            return
        if get_env_attr(env, "wait_delay") is None:
            return
        await env.wait_delay()

    def _env_action_dim(self, env_name: str | None) -> int:
        model_envs = self.model_cfg.get("envs", None)
        if env_name is not None and model_envs and env_name in model_envs:
            env_action_dim = model_envs[env_name].get("action_dim")
            if env_action_dim is not None:
                return int(env_action_dim)
        return int(self.model_cfg.action_dim)

    def _build_action_context(self, assignment: EnvAssignment) -> ActionContext:
        return ActionContext(
            model_type=str(self.model_cfg.model_type),
            num_action_chunks=int(self.model_cfg.num_action_chunks),
            action_dim=self._env_action_dim(assignment.name),
            policy=self.model_cfg.get("policy_setup", None),
            env_cfg=assignment.cfg,
        )

    @staticmethod
    def _prepare_actions(env: Any, raw_actions: Any, ctx: ActionContext) -> Any:
        """Adapt raw policy actions via ``env.prepare_actions``."""
        if isinstance(env, SyncEnvClient):
            return env.prepare_actions(raw_actions, ctx)
        prepare_fn = get_env_attr(env, "prepare_actions")
        if callable(prepare_fn):
            return prepare_fn(raw_actions, ctx)
        return ActionContext.to_numpy(raw_actions)

    @classmethod
    def _prepare_and_chunk_step(
        cls,
        env: Any,
        chunk_actions: Any,
        ctx: ActionContext,
        *,
        need_prepared_actions: bool = False,
    ) -> tuple[Any, Any]:
        """Adapt raw chunk actions on ``env`` and run ``chunk_step``."""
        if isinstance(env, SyncEnvClient) and not need_prepared_actions:
            return chunk_actions, env.chunk_step(chunk_actions, action_context=ctx)

        raw = (
            chunk_actions["raw_actions"]
            if isinstance(chunk_actions, dict)
            else chunk_actions
        )
        exec_actions = cls._prepare_actions(env, raw, ctx)
        step_input = (
            {**chunk_actions, "actions": exec_actions}
            if isinstance(chunk_actions, dict)
            else exec_actions
        )
        return exec_actions, env.chunk_step(step_input)

    def env_interact_step(
        self, chunk_actions: torch.Tensor, stage_id: int
    ) -> tuple[EnvOutput, dict[str, Any], dict[str, Any]]:
        """Execute a chunk and build environment output and LeRobot payload.

        ``obs_list`` in the payload stays post-action. The caller snapshots the
        observation from before this chunk for LeRobot action pairing.
        """
        ctx = self._build_action_context(self.train_assignment)
        env_info = {}

        (
            exec_actions,
            (
                obs_list,
                chunk_rewards,
                chunk_terminations,
                chunk_truncations,
                infos_list,
            ),
        ) = self._prepare_and_chunk_step(
            self.env_list[stage_id],
            chunk_actions,
            ctx,
            need_prepared_actions=self.enable_online_lerobot,
        )
        extracted_obs = obs_list
        infos = infos_list
        if isinstance(obs_list, (list, tuple)):
            extracted_obs = obs_list[-1] if obs_list else None
        if isinstance(infos_list, (list, tuple)):
            infos = infos_list[-1] if infos_list else None
        infos = infos or {}
        valid_action_mask = (
            infos.pop("valid_action_mask", None) if isinstance(infos, dict) else None
        )
        if valid_action_mask is not None and not isinstance(
            valid_action_mask, torch.Tensor
        ):
            valid_action_mask = torch.as_tensor(valid_action_mask, dtype=torch.bool)
        chunk_dones = torch.logical_or(chunk_terminations, chunk_truncations)
        final_obs = (
            self._build_chunk_final_obs(obs_list, infos_list)
            if self.use_external_reward_model
            else (
                infos["final_observation"]
                if isinstance(infos, dict) and "final_observation" in infos
                else None
            )
        )
        if not self.train_assignment.cfg.auto_reset:
            if self.train_assignment.cfg.ignore_terminations:
                truncated_envs = chunk_truncations.any(dim=-1)
                if truncated_envs.any():
                    assert truncated_envs.all()
                    if "episode" in infos:
                        for key in infos["episode"]:
                            env_info[key] = infos["episode"][key].cpu()
            else:
                if "episode" in infos:
                    for key in infos["episode"]:
                        env_info[key] = infos["episode"][key].cpu()
        elif chunk_dones.any():
            if "final_info" in infos:
                final_info = infos["final_info"]
                done_envs = chunk_dones.any(dim=-1)
                for key in final_info["episode"]:
                    env_info[key] = final_info["episode"][key][done_envs].cpu()

        intervene_actions = (
            infos["intervene_action"] if "intervene_action" in infos else None
        )
        intervene_flags = infos["intervene_flag"] if "intervene_flag" in infos else None
        rlt_switch_flags = (
            infos["rlt_switch_flags"] if "rlt_switch_flags" in infos else None
        )
        if self.train_assignment.cfg.auto_reset and chunk_dones.any():
            if "intervene_action" in infos["final_info"]:
                intervene_actions = infos["final_info"]["intervene_action"]
                intervene_flags = infos["final_info"]["intervene_flag"]

        env_output = EnvOutput(
            obs=extracted_obs,
            final_obs=final_obs,
            env_infos=infos if isinstance(infos, dict) else None,
            transition=EnvTransition(
                rewards=chunk_rewards,
                dones=chunk_dones,
                terminations=chunk_terminations,
                truncations=chunk_truncations,
                intervene_actions=intervene_actions,
                intervene_flags=intervene_flags,
                rlt_switch_flags=rlt_switch_flags,
                valid_action_mask=valid_action_mask,
            ),
        )
        chunk_step_payload = {
            "chunk_actions": exec_actions,
            "obs_list": obs_list,
            "terminations": chunk_terminations,
            "truncations": chunk_truncations,
            "infos_list": infos_list,
            "valid_action_mask": valid_action_mask,
        }
        return env_output, env_info, chunk_step_payload

    def env_evaluate_step(
        self, raw_actions: torch.Tensor, stage_id: int
    ) -> tuple[EnvOutput, dict[str, Any]]:
        """
        This function is used to evaluate the environment.
        """
        ctx = self._build_action_context(self.eval_assignment)
        env_info = {}

        _, (obs_list, _, chunk_terminations, chunk_truncations, infos_list) = (
            self._prepare_and_chunk_step(
                self.eval_env_list[stage_id],
                raw_actions,
                ctx,
                need_prepared_actions=False,
            )
        )
        extracted_obs = obs_list
        infos = infos_list
        if isinstance(obs_list, (list, tuple)):
            extracted_obs = obs_list[-1] if obs_list else None
        if isinstance(infos_list, (list, tuple)):
            infos = infos_list[-1] if infos_list else None
        if isinstance(infos, dict):
            infos.pop("valid_action_mask", None)
        chunk_dones = torch.logical_or(chunk_terminations, chunk_truncations)
        final_obs = (
            self._build_chunk_final_obs(obs_list, infos_list)
            if self.use_external_reward_model
            else (
                infos["final_observation"]
                if isinstance(infos, dict) and "final_observation" in infos
                else None
            )
        )

        current_dones = chunk_dones.any(dim=1)  # [num_envs] bool
        if self.eval_assignment.cfg.auto_reset:
            newly_done = current_dones
        else:
            prev = self.eval_prev_done[stage_id].to(current_dones.device)
            newly_done = current_dones & ~prev
            self.eval_prev_done[stage_id] = prev | current_dones

        if newly_done.any():
            if "final_info" in infos:
                final_info = infos["final_info"]
                for key in final_info["episode"]:
                    env_info[key] = final_info["episode"][key][newly_done].cpu()
            elif "episode" in infos:
                for key in infos["episode"]:
                    env_info[key] = infos["episode"][key][newly_done].cpu()

        rlt_switch_flags = (
            infos["rlt_switch_flags"] if "rlt_switch_flags" in infos else None
        )

        env_output = EnvOutput(
            obs=extracted_obs,
            final_obs=final_obs,
            env_infos=infos if isinstance(infos, dict) else None,
            transition=EnvTransition(
                dones=chunk_dones,
                terminations=chunk_terminations,
                truncations=chunk_truncations,
                rlt_switch_flags=rlt_switch_flags,
            ),
        )
        return env_output, env_info

    @staticmethod
    def _build_chunk_final_obs(obs_list, infos_list):
        """Copy the last observation and restore completed environments' terminal rows."""
        if not isinstance(obs_list, (list, tuple)) or len(obs_list) == 0:
            return None

        last_obs = obs_list[-1]
        if not isinstance(last_obs, dict):
            return None

        def replace_terminal_rows(
            observation: dict[str, Any], terminal: dict[str, Any], done_mask: np.ndarray
        ) -> None:
            for key, value in observation.items():
                if key not in terminal:
                    continue
                final_value = terminal[key]
                if isinstance(value, dict) and isinstance(final_value, dict):
                    replace_terminal_rows(value, final_value, done_mask)
                elif isinstance(value, torch.Tensor) and isinstance(
                    final_value, torch.Tensor
                ):
                    dst_mask = torch.as_tensor(done_mask, device=value.device)
                    src_mask = dst_mask.to(device=final_value.device)
                    value[dst_mask] = final_value[src_mask]
                elif isinstance(value, np.ndarray) and isinstance(
                    final_value, np.ndarray
                ):
                    value[done_mask] = final_value[done_mask]
                elif isinstance(value, list) and isinstance(final_value, list):
                    for index in np.flatnonzero(done_mask):
                        value[index] = copy.deepcopy(final_value[index])

        merged_final_obs = copy.deepcopy(last_obs)

        if not isinstance(infos_list, (list, tuple)):
            return merged_final_obs

        for step_infos in infos_list:
            if not isinstance(step_infos, dict):
                continue
            if (
                "final_observation" not in step_infos
                or "_final_observation" not in step_infos
            ):
                continue

            final_obs = step_infos["final_observation"]
            reset_mask = step_infos["_final_observation"]
            if final_obs is None or reset_mask is None:
                continue
            reset_mask = (
                reset_mask.detach().cpu().numpy()
                if isinstance(reset_mask, torch.Tensor)
                else np.asarray(reset_mask)
            )
            done_mask = (
                reset_mask.any(axis=-1)
                if reset_mask.ndim > 1
                else reset_mask.astype(bool)
            )
            if not done_mask.any():
                continue

            replace_terminal_rows(merged_final_obs, final_obs, done_mask)

        return merged_final_obs

    @staticmethod
    def _infer_rollout_batch_size(data: Any) -> int:
        """Infer the leading batch dimension of rollout or reward payloads."""

        if isinstance(data, torch.Tensor) or isinstance(data, np.ndarray):
            return int(data.shape[0])
        from rlinf.scheduler import infer_batch_size

        return infer_batch_size(data)

    def finish_rollout(self, mode="train"):
        # Seeds restart at zero for every env of a heterogeneous mode, so each env
        # writes its videos under its own name.
        if mode == "train":
            for i in range(self.stage_num):
                if self.train_assignment.cfg.video_cfg.save_video:
                    flush_video = get_env_attr(self.env_list[i], "flush_video")
                    if callable(flush_video):
                        flush_video(self.train_assignment.name)
                self.env_list[i].update_reset_state_ids()
        elif mode == "eval":
            for i in range(self.stage_num):
                if self.eval_assignment.cfg.video_cfg.save_video:
                    flush_video = get_env_attr(self.eval_env_list[i], "flush_video")
                    if callable(flush_video):
                        flush_video(self.eval_assignment.name)
                eval_env_cfg = self.eval_assignment.cfg
                if not eval_env_cfg.auto_reset and not eval_env_cfg.get(
                    "use_fixed_reset_state_ids", False
                ):
                    self.eval_env_list[i].update_reset_state_ids()

    def get_reward_model_output(
        self,
        env_output: EnvOutput,
        send_channel: Channel,
        recv_channel: Channel,
        stage_id: int | None = None,
        last_run: bool = False,
    ):
        if self.reward_mode in {"per_step", "history_buffer"}:
            observations = (
                env_output.final_obs
                if env_output.final_obs is not None
                else env_output.obs
            )
        elif self.reward_mode == "terminal" and env_output.final_obs is not None:
            observations = env_output.final_obs
        else:
            return None
        reward_input = dict(observations)
        if env_output.env_infos is not None:
            reward_input["env_infos"] = self._select_reward_env_infos(
                env_output.env_infos
            )

        dones = env_output.dones
        if dones is not None:
            if getattr(dones, "ndim", 0) > 1:
                dones = dones.any(dim=-1)
            reward_input["dones"] = dones

        if self.reward_mode == "history_buffer":
            if stage_id is None:
                raise ValueError("stage_id is required for history-buffer reward.")
            history_manager = self.train_history_managers[stage_id]
            history_manager.append_to_history_entries(observations)
            history_input, history_lengths = history_manager.build_history_input(
                dones=dones
            )
            reward_input["history_input"] = history_input
            self.history_lengths[stage_id] = dict(history_lengths)

        if last_run:
            reward_input.update(
                {
                    "last_run": torch.ones(
                        (self.train_num_envs_per_stage, 1), dtype=torch.bool
                    )
                }
            )
        self.send_to(
            group_name=self.cfg.reward.group_name,
            channel=send_channel,
            data=reward_input,
            tag="train_reward_obs",
            async_op=True,
            decoupled_mode=self.env_decoupled_mode,
        )
        reward_output = self.recv_from(
            group_name=self.cfg.reward.group_name,
            channel=recv_channel,
            tag="train_reward_obs",
            batch_size=self.train_batch_size,
            decoupled_mode=self.env_decoupled_mode,
        )
        if self.reward_mode != "terminal" or reward_output is None:
            return reward_output
        return self._scatter_terminal_reward_output(
            env_output=env_output, reward_output=reward_output
        )

    def _select_reward_env_infos(self, env_infos: dict[str, Any]) -> dict[str, Any]:
        reward_env_infos = {}
        for key in self.env_infos_reward_keys:
            if key not in env_infos:
                continue
            reward_env_infos[key] = clone_nested_to_cpu(env_infos[key])
        return reward_env_infos

    @staticmethod
    def _scatter_terminal_reward_output(
        env_output: EnvOutput,
        reward_output: torch.Tensor,
    ) -> torch.Tensor:
        if env_output.rewards is None or env_output.dones is None:
            return reward_output

        done_envs = env_output.dones.any(dim=1)
        sparse_rewards = torch.zeros_like(env_output.rewards, dtype=reward_output.dtype)
        if not done_envs.any():
            return sparse_rewards

        done_steps = env_output.dones.to(torch.int64).argmax(dim=1)
        sparse_rewards[done_envs, done_steps[done_envs]] = (
            reward_output[done_envs].reshape(-1).to(sparse_rewards.dtype)
        )
        return sparse_rewards

    def bootstrap_step(self) -> list[EnvOutput]:
        def get_zero_dones() -> torch.Tensor:
            return (
                torch.zeros((self.train_num_envs_per_stage,), dtype=bool)
                .unsqueeze(1)
                .repeat(1, self.model_cfg.num_action_chunks)
            )

        env_outputs: list[EnvOutput] = []
        if not self.train_assignment.cfg.auto_reset:
            from concurrent.futures import ThreadPoolExecutor

            from rlinf.envs import EnvRegistry

            policy = EnvRegistry.get_config_policy(self.train_assignment.cfg.env_type)
            if self.stage_num > 1 and policy.supports_concurrent_reset:
                with ThreadPoolExecutor(max_workers=self.stage_num) as pool:
                    reset_results = list(
                        pool.map(self._reset_env_start, self.env_list[: self.stage_num])
                    )
            else:
                reset_results = [
                    self._reset_env_start(self.env_list[stage_id])
                    for stage_id in range(self.stage_num)
                ]
            for extracted_obs, infos in reset_results:
                dones = get_zero_dones()
                terminations = dones.clone()
                truncations = dones.clone()

                env_output = EnvOutput(
                    obs=extracted_obs,
                    transition=EnvTransition(
                        dones=dones,
                        terminations=terminations,
                        truncations=truncations,
                    ),
                    final_obs=(
                        infos["final_observation"]
                        if "final_observation" in infos
                        else None
                    ),
                    env_infos=infos if isinstance(infos, dict) else None,
                )
                env_outputs.append(env_output)
        else:
            dones = get_zero_dones()
            terminations = dones.clone()
            truncations = dones.clone()

            for stage_id in range(self.stage_num):
                env_output = EnvOutput(
                    obs=self.last_obs_list[stage_id],
                    transition=EnvTransition(
                        dones=dones,
                        terminations=terminations,
                        truncations=truncations,
                        intervene_actions=self.last_intervened_info_list[stage_id][0],
                        intervene_flags=self.last_intervened_info_list[stage_id][1],
                    ),
                )
                env_outputs.append(env_output)

        return env_outputs

    def _build_rollout_input_data(self, env_batch: dict[str, Any]) -> dict[str, Any]:
        final_obs = env_batch["final_obs"]
        data = {
            "obs": self._eval_policy_obs_spec.apply(env_batch["obs"]),
            "final_obs": (
                self._eval_policy_obs_spec.apply(final_obs)
                if final_obs is not None
                else None
            ),
        }
        if self.enable_prefix:
            data["rlt_switch_flags"] = env_batch.get("rlt_switch_flags", None)
            data["intervene_flags"] = env_batch.get("intervene_flags", None)
            data["dones"] = env_batch.get("dones", None)
        return data

    def _select_trajectory_infos(
        self,
        env_infos: dict[str, Any] | None,
        env: Any,
    ) -> dict[str, torch.Tensor] | None:
        """Export only the diagnostic fields declared by the environment."""
        if not self.export_trajectory_infos or not isinstance(env_infos, dict):
            return None
        export_spec = get_env_attr(env, "trajectory_info_spec")
        if not callable(export_spec):
            return None
        selected = {}
        batch_size = int(get_env_attr(env, "num_envs"))
        for key, dtype in export_spec().items():
            value = env_infos.get(key)
            if value is None:
                final_info = env_infos.get("final_info")
                if isinstance(final_info, dict):
                    value = final_info.get(key)
            if value is None:
                continue
            normalized = torch.as_tensor(value, dtype=dtype)
            if normalized.ndim == 0 or normalized.shape[0] != batch_size:
                raise ValueError(
                    f"Trajectory info {key!r} expected leading batch {batch_size}, "
                    f"got shape {tuple(normalized.shape)}."
                )
            selected[key] = normalized.reshape(batch_size, -1)[:, -1:]
        return selected or None

    def _build_env_transition(
        self,
        env_output: EnvOutput,
        *,
        stage_id: int | None = None,
        reward_model_output: torch.Tensor | None = None,
        chunk_step_data: dict[str, Any] | None = None,
    ) -> EnvTransition:
        """Attach collector metadata to one environment transition."""
        reward_assign_lengths = None
        if (
            stage_id is not None
            and reward_model_output is not None
            and self.reward_mode == "history_buffer"
            and self.history_reward_assign
        ):
            reward_assign_lengths = [
                min(
                    lengths[env_id]
                    for lengths in self.history_lengths[stage_id].values()
                )
                for env_id in range(self.train_num_envs_per_stage)
            ]
        return env_output.transition.with_trajectory_data(
            reward_model_output=reward_model_output,
            reward_assign_lengths=reward_assign_lengths,
            episode_data=chunk_step_data if self.enable_online_lerobot else None,
            trajectory_infos=(
                self._select_trajectory_infos(
                    env_output.env_infos, self.env_list[stage_id]
                )
                if stage_id is not None
                else None
            ),
        )

    def _train_policy_obs(
        self, env_output: EnvOutput, obs: dict[str, Any]
    ) -> dict[str, Any]:
        """Return the copy of a train observation that goes to the policy."""
        return self._train_policy_obs_spec.apply(env_output.prepare_observations(obs))

    def _build_policy_input(
        self,
        env_output: EnvOutput,
    ) -> PolicyInput:
        """Build the model input without trajectory-owned environment data."""
        return PolicyInput(
            obs=self._train_policy_obs(env_output, env_output.obs),
            rlt_switch_flags=env_output.rlt_switch_flags,
            intervene_flags=env_output.intervene_flags,
            dones=env_output.dones,
        )

    def _send_policy_input(
        self,
        rollout_channel: Channel,
        policy_input: PolicyInput,
        stage_id: int,
        key: TrajectoryKey | None,
    ) -> None:
        if key is not None:
            policy_input.sources = [
                TrajectorySource(key=key, size=self.train_num_envs_per_stage)
            ]
        # Rollout does not reply to a request that carries its own actions, so
        # the stage runs them at once while the request is still in transit.
        supplies_actions = not policy_input.requires_inference
        if supplies_actions:
            self._supplied_actions[stage_id] = policy_input.external_actions
        if self._session_proxy is None:
            route_key = (
                (key.step_id if key is not None else self._trajectory_step)
                if self.env_decoupled_mode
                else stage_id
            )
            self.send_to(
                group_name=self.cfg.rollout.group_name,
                channel=rollout_channel,
                data=policy_input,
                mode="train",
                tag="policy",
                route_key=route_key,
                async_op=supplies_actions,
                batch_size=self.train_batch_size,
                split_fn=self._policy_input_split_fn or PolicyInput.split,
                decoupled_mode=self.env_decoupled_mode,
            )
        else:
            if not (policy_input.is_last or supplies_actions) and (
                ("train", stage_id) in self._pending_proxy_tasks
            ):
                raise RuntimeError(
                    f"Expected no pending train proxy task for stage_id={stage_id}, "
                    f"found {self._pending_proxy_tasks[('train', stage_id)]!r}."
                )
            if is_compression_enabled(self.obs_compression_cfg):
                self._compress_policy_input(policy_input)
            task = asyncio.create_task(
                self._session_proxy.embodied_step(
                    policy_input,
                    stage_id=stage_id,
                )
            )
            if policy_input.is_last or supplies_actions:
                self._pending_proxy_commits.append(task)
            else:
                self._pending_proxy_tasks[("train", stage_id)] = task

    def _publish_step(
        self,
        rollout_channel: Channel,
        env_output: EnvOutput,
        initial_transition: EnvTransition,
        reward_model_output: torch.Tensor | None,
        chunk_step_data: dict[str, Any] | None,
        epoch_id: int,
        chunk_id: int,
        stage_id: int,
    ) -> EnvPart | None:
        """Publish one environment outcome and schedule its next model input."""
        # The policy and environment halves of a chunk share this identity.
        key = TrajectoryKey(
            self._trajectory_step, epoch_id, self._rank, stage_id, chunk_id
        )
        source = TrajectorySource(key=key, size=self.train_num_envs_per_stage)
        is_last = chunk_id == self.n_train_chunk_steps - 1
        has_terminal_state = env_output.dones is not None and bool(
            env_output.dones.any()
        )
        # A terminal forward pass supplies value/transition data, not actions.
        needs_terminal = (
            self.collect_final_values
            and not self.enable_online_lerobot
            and (is_last or has_terminal_state)
        )

        next_obs_override = None
        if has_terminal_state and env_output.final_obs is not None:
            next_obs_override = env_output.final_obs

        next_key = None
        if not is_last:
            next_key = TrajectoryKey(
                self._trajectory_step,
                epoch_id,
                self._rank,
                stage_id,
                chunk_id + 1,
            )
        continue_smooth = self.smooth_intervene.on_chunk_done(
            stage_id,
            env_output.intervene_flags,
            env_output.dones,
            env=(self.env_list[stage_id] if self.smooth_intervene.enabled else None),
        )
        if continue_smooth and not is_last:
            policy_input = self.smooth_intervene.build_external_policy_input(
                stage_id,
                env=self.env_list[stage_id],
                obs=self._train_policy_obs(env_output, env_output.obs),
            )
        else:
            policy_input = self._build_policy_input(env_output)
        # Piggyback the completed transition on the next policy request so
        # Rollout remains the Actor channel's only producer.
        env_part = EnvPart(
            sources=[source],
            transition=self._build_env_transition(
                env_output,
                stage_id=stage_id,
                reward_model_output=reward_model_output,
                chunk_step_data=chunk_step_data,
            ),
            next_obs=(
                self._train_policy_obs(env_output, next_obs_override)
                if next_obs_override is not None
                else None
            ),
            requires_inference=needs_terminal,
            # Only chunk zero owns the boundary before the first action.
            initial_transition=initial_transition if chunk_id == 0 else None,
        )
        policy_input.env_parts = [env_part]
        policy_input.is_last = is_last
        self._send_policy_input(
            rollout_channel,
            policy_input,
            stage_id,
            next_key,
        )
        return None

    def _split_and_compress_obs(
        self, data: dict[str, Any], split_sizes: list[int]
    ) -> list[dict[str, Any]]:
        """Split a rollout-input payload by batch, then compress each shard.

        Used as the ``split_fn`` for observation ``send_to`` calls when
        ``env.obs_compression`` is enabled. Splitting first keeps the
        scheduler's ``infer_batch_size`` / ``split_batch`` operating on plain
        tensors; compression is applied per shard so the rollout worker can
        reconstruct it after receiving. When compression is disabled this
        function is not installed and the default ``split_batch`` is used.
        """
        from rlinf.scheduler.worker.routing import split_batch

        return [
            compress_obs(shard, self.obs_compression_cfg)
            for shard in split_batch(data, split_sizes)
        ]

    def _compress_policy_input(self, policy_input: PolicyInput) -> None:
        """Compress observation tensors inside a policy request."""
        policy_input.obs = compress_obs(policy_input.obs, self.obs_compression_cfg)
        for env_part in policy_input.env_parts:
            if env_part is not None and env_part.next_obs is not None:
                env_part.next_obs = compress_obs(
                    env_part.next_obs, self.obs_compression_cfg
                )

    def _split_and_compress_policy_input(
        self, policy_input: PolicyInput, split_sizes: list[int]
    ) -> list[PolicyInput]:
        """Split a policy request, then compress its observation payloads."""
        shards = policy_input.split(split_sizes)
        for shard in shards:
            self._compress_policy_input(shard)
        return shards

    def _send_train_bootstrap(
        self,
        rollout_channel: Channel,
        env_outputs: list[EnvOutput],
        step_id: int,
        epoch_id: int,
    ) -> None:
        for stage_id in range(self.stage_num):
            # Bootstrap starts chunk zero; no earlier transition exists yet.
            key = TrajectoryKey(step_id, epoch_id, self._rank, stage_id, 0)
            if self.smooth_intervene.is_active(stage_id):
                policy_input = self.smooth_intervene.build_external_policy_input(
                    stage_id,
                    env=self.env_list[stage_id],
                    obs=self._train_policy_obs(
                        env_outputs[stage_id], env_outputs[stage_id].obs
                    ),
                )
            else:
                policy_input = self._build_policy_input(env_outputs[stage_id])
            policy_input.env_parts = [None]
            self._send_policy_input(
                rollout_channel,
                policy_input,
                stage_id,
                key,
            )

    def _bootstrap_and_send_train(
        self,
        rollout_channel: Channel,
        step_id: int,
        epoch_id: int,
    ) -> list[EnvOutput]:
        env_outputs = self.bootstrap_step()
        self._send_train_bootstrap(
            rollout_channel,
            env_outputs,
            step_id,
            epoch_id,
        )
        return env_outputs

    def prefetch_train_bootstrap(
        self,
        rollout_channel: Channel,
    ) -> None:
        """Prepare and send the first env batch for the next training rollout."""
        if self._prefetched_train_bootstrap is not None:
            raise RuntimeError(
                "A prefetched train bootstrap already exists. "
                "Call interact() to consume it before prefetching again."
            )
        if self._session_proxy is None:
            self._prefetched_train_bootstrap = self._bootstrap_and_send_train(
                rollout_channel,
                self._trajectory_step,
                0,
            )
        else:
            # With a resident session server, only overlap the env reset here;
            # defer dispatching the RPC until interact() runs after weight sync
            # and rollout reload finish.
            self._prefetched_train_bootstrap = self.bootstrap_step()

    @staticmethod
    def record_env_metrics(
        env_metrics: dict[str, list],
        env_info: dict[str, Any],
    ):
        for key, value in env_info.items():
            env_metrics.setdefault(key, []).append(value)

    def store_last_obs_and_intervened_info(self, env_output_list: list[EnvOutput]):
        self.last_obs_list = [env_output.obs for env_output in env_output_list]
        self.last_intervened_info_list = [
            (env_output.intervene_actions, env_output.intervene_flags)
            for env_output in env_output_list
        ]

    @staticmethod
    def _infer_action_batch_size(actions: Any) -> int:
        """Infer the batch dimension of a policy response."""
        if isinstance(actions, ActionPayload):
            actions = actions.actions
        elif isinstance(actions, dict):
            actions = actions["actions"]
        elif hasattr(actions, "actions"):
            actions = actions.actions
        return int(actions.shape[0])

    @staticmethod
    def _consume_action_payload(payload: Any, env: Any) -> torch.Tensor:
        """Apply optional rollout diagnostics and return executable actions."""
        if isinstance(payload, ActionPayload):
            if payload.rollout_infos:
                get_rollout_info_receiver(env)(payload.rollout_infos)
            return payload.actions
        # Other rollout backends may return their own action response object.
        if hasattr(payload, "actions"):
            return payload.actions
        return payload

    @staticmethod
    def _merge_action_batches(batches: list[Any]) -> Any:
        """Merge action feedback while preserving other backends' payloads."""
        if len(batches) > 1 and isinstance(batches[0], ActionPayload):
            return ActionPayload.merge(batches)
        return merge_batches(batches)

    async def _recv_actions(
        self,
        input_channel: Channel,
        stage_id: int,
        *,
        mode: Literal["train", "eval"] = "train",
    ) -> Any:
        """Return supplied train actions or receive a reply on the mode's route."""
        supplied = (
            self._supplied_actions.pop(stage_id, None) if mode == "train" else None
        )
        if supplied is not None:
            actions = supplied
        elif self._session_proxy is None:
            if mode == "eval":
                tag = "eval_rollout_results"
                batch_size = self.eval_batch_size
            else:
                tag = "train_policy" if self.env_decoupled_mode else "policy"
                batch_size = self.train_batch_size
            actions = await self.recv_from(
                group_name=self.cfg.rollout.group_name,
                channel=input_channel,
                tag=tag,
                route_key=stage_id if not self.env_decoupled_mode else None,
                batch_size=batch_size,
                merge_fn=self._merge_action_batches,
                infer_batch_size_fn=self._infer_action_batch_size,
                async_op=True,
                decoupled_mode=self.env_decoupled_mode,
            ).async_wait()
        else:
            key = (mode, stage_id)
            task = self._pending_proxy_tasks.get(key)
            if task is None:
                raise RuntimeError(
                    f"Expected pending {mode} proxy task for stage_id={stage_id}, "
                    f"found keys {sorted(self._pending_proxy_tasks)}."
                )
            try:
                actions = await task
            finally:
                if self._pending_proxy_tasks.get(key) is task:
                    self._pending_proxy_tasks.pop(key, None)
        return actions

    async def _run_interact_once(
        self,
        input_channel: Channel,
        rollout_channel: Channel,
        reward_channel: Channel | None,
        *,
        cooperative_yield: bool,
    ) -> dict[str, torch.Tensor]:
        task = asyncio.create_task(
            self._run_interact_once_impl(
                input_channel,
                rollout_channel,
                reward_channel,
                cooperative_yield=cooperative_yield,
            )
        )
        self._interact_future = task
        try:
            return await task
        finally:
            if self._interact_future is task:
                self._interact_future = None

    async def _run_interact_once_impl(
        self,
        input_channel: Channel,
        rollout_channel: Channel,
        reward_channel: Channel | None,
        *,
        cooperative_yield: bool,
    ) -> dict[str, torch.Tensor]:
        env_metrics = defaultdict(list)

        try:
            for epoch in range(self.rollout_epoch):
                if epoch == 0 and self._prefetched_train_bootstrap is not None:
                    env_outputs = self._prefetched_train_bootstrap
                    self._prefetched_train_bootstrap = None
                    if self._session_proxy is not None:
                        self._send_train_bootstrap(
                            rollout_channel,
                            env_outputs,
                            self._trajectory_step,
                            epoch,
                        )
                else:
                    env_outputs = self._bootstrap_and_send_train(
                        rollout_channel,
                        self._trajectory_step,
                        epoch,
                    )
                # Preserve the pre-action boundary until chunk zero completes.
                initial_transitions = [
                    self._build_env_transition(env_output) for env_output in env_outputs
                ]

                for stage_id in range(self.stage_num):
                    await self._maybe_wait_env_delay(stage_id)

                for chunk_step_idx in range(self.n_train_chunk_steps):
                    for stage_id in range(self.stage_num):
                        if cooperative_yield:
                            await asyncio.sleep(0)

                        action_payload = await self._recv_actions(
                            input_channel, stage_id
                        )
                        actions = self._consume_action_payload(
                            action_payload,
                            self.env_list[stage_id],
                        )
                        self.smooth_intervene.remember_actions(stage_id, actions)

                        if self.enable_online_lerobot:
                            # Snapshot before stepping; environments may reuse obs buffers.
                            initial_observation = clone_nested_to_cpu(
                                env_outputs[stage_id].obs
                            )
                        env_output, env_info, chunk_step_data = self.env_interact_step(
                            actions,
                            stage_id,
                        )
                        if self.enable_online_lerobot:
                            chunk_step_data["initial_observation"] = initial_observation
                        # Delay the next observation without blocking other worker tasks.
                        await self._maybe_wait_env_delay(stage_id)

                        reward_model_output = None
                        if reward_channel is not None:
                            reward_model_output = self.get_reward_model_output(
                                env_output,
                                send_channel=reward_channel,
                                recv_channel=input_channel,
                                stage_id=stage_id,
                                last_run=(
                                    epoch == self.rollout_epoch - 1
                                    and chunk_step_idx == self.n_train_chunk_steps - 1
                                ),
                            )
                            if reward_model_output is not None:
                                env_metrics["reward_model_output"].append(
                                    reward_model_output.detach()
                                    .float()
                                    .reshape(-1)
                                    .cpu()
                                )

                        self._publish_step(
                            rollout_channel,
                            env_output,
                            initial_transitions[stage_id],
                            reward_model_output,
                            chunk_step_data,
                            epoch,
                            chunk_step_idx,
                            stage_id,
                        )
                        stage_env = self.env_list[stage_id]
                        if (
                            "insert_delay_metrics" in stage_env.methods
                            if isinstance(stage_env, SyncEnvClient)
                            else get_env_attr(stage_env, "insert_delay_metrics")
                            is not None
                        ):
                            env_metrics["time/interact_delay"].append(
                                stage_env.insert_delay_metrics()
                            )
                        env_outputs[stage_id] = env_output
                        should_record = (
                            self.train_assignment.cfg.auto_reset
                            or self.train_assignment.cfg.ignore_terminations
                            or chunk_step_idx == self.n_train_chunk_steps - 1
                        )
                        if should_record:
                            self.record_env_metrics(env_metrics, env_info)

                if self._session_proxy is not None and self._pending_proxy_commits:
                    commits = list(self._pending_proxy_commits)
                    await asyncio.gather(*commits)
                    self._pending_proxy_commits.clear()
                self.store_last_obs_and_intervened_info(env_outputs)
                self.finish_rollout()
        except BaseException:
            if self._session_proxy is not None:
                await self._cancel_pending_proxy_tasks()
            raise
        self._trajectory_step += 1

        for key, value in env_metrics.items():
            env_metrics[key] = torch.cat(value, dim=0).contiguous().cpu()

        return {**env_metrics, **self.train_assignment.scoped(env_metrics)}

    def set_session_proxy(self, session_proxy: Any) -> None:
        """Bind a transport-agnostic :class:`SessionProxy` for session-server rollouts."""
        session_proxy.bind_caller(
            rank=self._rank,
            node_rank=max(0, int(self._cluster_node_rank)),
        )
        self._session_proxy = session_proxy

    async def _cancel_pending_proxy_tasks(self) -> None:
        """Cancel and drain any pending proxy RPC tasks."""
        pending = list(self._pending_proxy_tasks.values()) + list(
            self._pending_proxy_commits
        )
        self._pending_proxy_tasks.clear()
        self._pending_proxy_commits.clear()
        for task in pending:
            if not task.done():
                task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

    async def close_session_proxy(self) -> None:
        """Cancel active proxy rollouts/RPCs and close lazily opened proxy clients."""
        interact_task = self._interact_task
        if interact_task is not None and not interact_task.done():
            interact_task.cancel()
            await asyncio.gather(interact_task, return_exceptions=True)
            if self._interact_task is interact_task:
                self._interact_task = None
        interact_future = self._interact_future
        if interact_future is not None and not interact_future.done():
            interact_future.cancel()
            await asyncio.gather(interact_future, return_exceptions=True)
            if self._interact_future is interact_future:
                self._interact_future = None
        eval_future = self._eval_future
        if eval_future is not None and not eval_future.done():
            eval_future.cancel()
            await asyncio.gather(eval_future, return_exceptions=True)
            if self._eval_future is eval_future:
                self._eval_future = None
        await self._cancel_pending_proxy_tasks()
        if self._session_proxy is not None:
            proxy = self._session_proxy
            self._session_proxy = None
            await proxy.aclose()

    async def interact(
        self,
        input_channel: Channel,
        rollout_channel: Channel,
        reward_channel: Channel | None,
    ):
        env_metrics = await self._run_interact_once(
            input_channel,
            rollout_channel,
            reward_channel,
            cooperative_yield=False,
        )

        for env in self.env_list:
            if self.train_enable_offload:
                get_env_attr(env, "offload")()

        return env_metrics

    def supports_cooperative_stop(self) -> bool:
        return (
            inspect.iscoroutinefunction(self.evaluate)
            and bool(self.eval_env_list)
            and all(
                get_env_attr(env, "supports_cooperative_stop", False)
                for env in self.eval_env_list
            )
        )

    async def evaluate(
        self,
        input_channel: Channel | None = None,
        rollout_channel: Channel | None = None,
    ):
        if self.should_stop:
            result = {}
        elif self._session_proxy is None:
            assert input_channel is not None and rollout_channel is not None, (
                "Channel evaluation requires both input_channel and rollout_channel, "
                f"got input_channel={input_channel!r}, rollout_channel={rollout_channel!r}."
            )
            if not self.supports_cooperative_stop():
                result = self._evaluate(input_channel, rollout_channel)
            else:
                self._eval_future = asyncio.get_running_loop().run_in_executor(
                    None, self._evaluate_stoppable, input_channel, rollout_channel
                )
                try:
                    result = await asyncio.shield(self._eval_future)
                finally:
                    if self._eval_future is not None and self._eval_future.done():
                        self._eval_future = None
        else:
            self._eval_future = asyncio.create_task(self._evaluate_with_proxy())
            try:
                result = await asyncio.shield(self._eval_future)
            finally:
                if self._eval_future is not None and self._eval_future.done():
                    self._eval_future = None
        return result

    async def _evaluate_with_proxy(self):
        eval_metrics = defaultdict(list)
        early_stop_on_done = self.eval_assignment.cfg.get("early_stop_on_done", False)
        if self.eval_rollout_epoch > 0:
            eval_budget_steps = (
                self.eval_rollout_epoch
                * self.n_eval_chunk_steps
                * self.model_cfg.num_action_chunks
            )
            for stage_id in range(self.stage_num):
                set_budget = get_env_attr(
                    self.eval_env_list[stage_id], "set_eval_budget_steps"
                )
                if callable(set_budget):
                    set_budget(eval_budget_steps)

        def _submit_eval(
            env_output: EnvOutput, stage_id: int, *, force_reset: bool = False
        ) -> asyncio.Task:
            env_batch = self._build_rollout_input_data(env_output.to_dict())
            obs = env_batch["obs"]
            if is_compression_enabled(self.obs_compression_cfg):
                obs = compress_obs(obs, self.obs_compression_cfg)
            if force_reset:
                reset: bool | list[bool] = True
            elif env_output.dones is not None:
                dones_tensor = torch.as_tensor(env_output.dones, dtype=torch.bool)
                per_env_done = (
                    dones_tensor.any(dim=tuple(range(1, dones_tensor.ndim)))
                    if dones_tensor.ndim > 1
                    else dones_tensor
                )
                done_list = [bool(flag) for flag in per_env_done.cpu().tolist()]
                if not any(done_list):
                    reset = False
                elif all(done_list):
                    reset = True
                else:
                    reset = done_list
            else:
                reset = env_batch.get("final_obs") is not None
            return asyncio.create_task(
                self._session_proxy.embodied_eval(
                    obs,
                    stage_id=stage_id,
                    reset=reset,
                )
            )

        cooperative = self.supports_cooperative_stop()
        pending_eval: dict[int, asyncio.Task] = {}
        self._active_proxy_eval_tasks = pending_eval
        eval_stopped = False
        try:
            for eval_rollout_epoch in range(self.eval_rollout_epoch):
                if self.should_stop:
                    eval_stopped = True
                    break
                if (
                    not self.eval_assignment.cfg.auto_reset
                    or eval_rollout_epoch == 0
                    or not pending_eval
                ):
                    for stage_id in range(self.stage_num):
                        self.eval_prev_done[stage_id] = torch.zeros(
                            self.eval_num_envs_per_stage, dtype=torch.bool
                        )
                        if cooperative:
                            extracted_obs, infos = await asyncio.to_thread(
                                self._reset_env_start, self.eval_env_list[stage_id]
                            )
                        else:
                            extracted_obs, infos = self._reset_env_start(
                                self.eval_env_list[stage_id]
                            )
                        if self.should_stop:
                            eval_stopped = True
                            break
                        env_output = EnvOutput(
                            obs=extracted_obs,
                            final_obs=(
                                infos["final_observation"]
                                if "final_observation" in infos
                                else None
                            ),
                            env_infos=infos if isinstance(infos, dict) else None,
                        )
                        pending_eval[stage_id] = _submit_eval(
                            env_output, stage_id, force_reset=True
                        )
                if eval_stopped:
                    break

                eval_epoch_done = False
                for eval_step in range(self.n_eval_chunk_steps):
                    for stage_id in range(self.stage_num):
                        if self.should_stop:
                            eval_stopped = True
                            break
                        eval_rpc_task = pending_eval[stage_id]
                        try:
                            action_payload = await eval_rpc_task
                        except asyncio.CancelledError:
                            if not self.should_stop:
                                raise
                            eval_stopped = True
                            break
                        finally:
                            pending_eval.pop(stage_id, None)
                        if self.should_stop:
                            eval_stopped = True
                            break
                        raw_chunk_actions = self._consume_action_payload(
                            action_payload,
                            self.eval_env_list[stage_id],
                        )
                        if isinstance(raw_chunk_actions, torch.Tensor):
                            raw_chunk_actions = raw_chunk_actions.detach().cpu().numpy()
                        else:
                            raw_chunk_actions = np.asarray(raw_chunk_actions)
                        if cooperative:
                            env_output, env_info = await asyncio.to_thread(
                                self.env_evaluate_step, raw_chunk_actions, stage_id
                            )
                        else:
                            env_output, env_info = self.env_evaluate_step(
                                raw_chunk_actions, stage_id
                            )
                        if self.should_stop:
                            eval_stopped = True
                            break

                        for key, value in env_info.items():
                            eval_metrics[key].append(value)

                        if (
                            early_stop_on_done
                            and env_output.dones is not None
                            and env_output.dones.any()
                            and eval_step < self.n_eval_chunk_steps - 1
                        ):
                            eval_epoch_done = True
                            break

                        if self.eval_assignment.cfg.auto_reset:
                            if (
                                eval_rollout_epoch == self.eval_rollout_epoch - 1
                                and eval_step == self.n_eval_chunk_steps - 1
                            ):
                                continue
                        else:
                            if eval_step == self.n_eval_chunk_steps - 1:
                                continue
                        pending_eval[stage_id] = _submit_eval(env_output, stage_id)

                    if eval_epoch_done or eval_stopped:
                        break

                if eval_stopped:
                    break

                if eval_epoch_done and pending_eval:
                    for task in pending_eval.values():
                        if not task.done():
                            task.cancel()
                    await asyncio.gather(*pending_eval.values(), return_exceptions=True)
                    pending_eval.clear()

                self.finish_rollout(mode="eval")
        except KeyboardInterrupt:
            if not self.should_stop:
                raise
            eval_stopped = True
        finally:
            if pending_eval:
                for task in pending_eval.values():
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*pending_eval.values(), return_exceptions=True)
                pending_eval.clear()
            if self._active_proxy_eval_tasks is pending_eval:
                self._active_proxy_eval_tasks = {}

        if eval_stopped:
            result = {}
        else:
            for stage_id in range(self.stage_num):
                if self.eval_enable_offload:
                    get_env_attr(self.eval_env_list[stage_id], "offload")()

            for key, value in eval_metrics.items():
                eval_metrics[key] = torch.cat(value, dim=0).contiguous().cpu()

            result = {**eval_metrics, **self.eval_assignment.scoped(eval_metrics)}
        return result

    def _evaluate_stoppable(self, input_channel: Channel, rollout_channel: Channel):
        try:
            return self._evaluate(input_channel, rollout_channel, cooperative=True)
        except KeyboardInterrupt:
            if not self.should_stop:
                raise
            return {}

    def _evaluate(
        self, input_channel: Channel, rollout_channel: Channel, cooperative=False
    ):
        eval_metrics = defaultdict(list)
        early_stop_on_done = self.eval_assignment.cfg.get("early_stop_on_done", False)
        if self.eval_rollout_epoch > 0:
            eval_budget_steps = (
                self.eval_rollout_epoch
                * self.n_eval_chunk_steps
                * self.model_cfg.num_action_chunks
            )
            for stage_id in range(self.stage_num):
                set_budget = get_env_attr(
                    self.eval_env_list[stage_id], "set_eval_budget_steps"
                )
                if callable(set_budget):
                    set_budget(eval_budget_steps)
        for eval_rollout_epoch in range(self.eval_rollout_epoch):
            if not self.eval_assignment.cfg.auto_reset or eval_rollout_epoch == 0:
                for stage_id in range(self.stage_num):
                    self.eval_prev_done[stage_id] = torch.zeros(
                        self.eval_num_envs_per_stage, dtype=torch.bool
                    )
                    extracted_obs, infos = self._reset_env_start(
                        self.eval_env_list[stage_id]
                    )
                    env_output = EnvOutput(
                        obs=extracted_obs,
                        final_obs=(
                            infos["final_observation"]
                            if "final_observation" in infos
                            else None
                        ),
                        env_infos=infos if isinstance(infos, dict) else None,
                    )
                    env_batch = env_output.to_dict()
                    self.send_to(
                        group_name=self.cfg.rollout.group_name,
                        channel=rollout_channel,
                        data=self._build_rollout_input_data(env_batch),
                        split_fn=self._obs_split_fn,
                        mode="eval",
                        tag="rollout_results",
                        route_key=stage_id if not self.env_decoupled_mode else None,
                        decoupled_mode=self.env_decoupled_mode,
                    )

            eval_epoch_done = False
            for eval_step in range(self.n_eval_chunk_steps):
                for stage_id in range(self.stage_num):
                    action_work = self.recv_from(
                        group_name=self.cfg.rollout.group_name,
                        channel=input_channel,
                        tag="eval_rollout_results",
                        route_key=stage_id if not self.env_decoupled_mode else None,
                        batch_size=self.eval_batch_size,
                        merge_fn=self._merge_action_batches,
                        infer_batch_size_fn=self._infer_action_batch_size,
                        async_op=True,
                        decoupled_mode=self.env_decoupled_mode,
                    )
                    while (
                        cooperative and not action_work.done() and not self.should_stop
                    ):
                        time.sleep(0.01)
                    if cooperative and self.should_stop:
                        return {}
                    action_payload = action_work.wait()
                    raw_chunk_actions = self._consume_action_payload(
                        action_payload,
                        self.eval_env_list[stage_id],
                    )
                    if isinstance(raw_chunk_actions, torch.Tensor):
                        raw_chunk_actions = raw_chunk_actions.detach().cpu().numpy()
                    else:
                        raw_chunk_actions = np.asarray(raw_chunk_actions)
                    env_output, env_info = self.env_evaluate_step(
                        raw_chunk_actions, stage_id
                    )

                    for key, value in env_info.items():
                        eval_metrics[key].append(value)

                    if (
                        early_stop_on_done
                        and env_output.dones is not None
                        and env_output.dones.any()
                        and eval_step < self.n_eval_chunk_steps - 1
                    ):
                        env_batch = self._build_rollout_input_data(env_output.to_dict())
                        env_batch["eval_epoch_done"] = True
                        self.send_to(
                            group_name=self.cfg.rollout.group_name,
                            channel=rollout_channel,
                            data=env_batch,
                            split_fn=self._obs_split_fn,
                            mode="eval",
                            tag="rollout_results",
                            route_key=stage_id if not self.env_decoupled_mode else None,
                            decoupled_mode=self.env_decoupled_mode,
                        )
                        eval_epoch_done = True
                        break

                    if self.eval_assignment.cfg.auto_reset:
                        if (
                            eval_rollout_epoch == self.eval_rollout_epoch - 1
                            and eval_step == self.n_eval_chunk_steps - 1
                        ):
                            continue
                    else:
                        if eval_step == self.n_eval_chunk_steps - 1:
                            continue
                    env_batch = env_output.to_dict()
                    self.send_to(
                        group_name=self.cfg.rollout.group_name,
                        channel=rollout_channel,
                        data=self._build_rollout_input_data(env_batch),
                        split_fn=self._obs_split_fn,
                        mode="eval",
                        tag="rollout_results",
                        route_key=stage_id if not self.env_decoupled_mode else None,
                        decoupled_mode=self.env_decoupled_mode,
                    )

                if eval_epoch_done:
                    break

            self.finish_rollout(mode="eval")
        for stage_id in range(self.stage_num):
            if self.eval_enable_offload:
                get_env_attr(self.eval_env_list[stage_id], "offload")()

        for key, value in eval_metrics.items():
            eval_metrics[key] = torch.cat(value, dim=0).contiguous().cpu()

        return {**eval_metrics, **self.eval_assignment.scoped(eval_metrics)}

    def finalize_eval_results(
        self, env_results: list[dict | None], step: int | None = None
    ) -> tuple[dict[str, float], str | None] | None:
        """Summarize and optionally export eval results when the env provides a hook."""
        if not getattr(self, "eval_env_list", None):
            return None
        eval_env = self.eval_env_list[0]
        finalize_fn = get_env_attr(eval_env, "finalize_eval_results")
        if not callable(finalize_fn):
            return None
        cfg_arg: Any = (
            OmegaConf.to_container(self.cfg, resolve=True)
            if isinstance(eval_env, SyncEnvClient) and OmegaConf.is_config(self.cfg)
            else self.cfg
        )
        return finalize_fn(cfg_arg, env_results, step=step)

    async def close_eval_envs(self) -> None:
        self.should_stop = True
        self.log_info("Closing evaluation environments.")
        first_error: BaseException | None = None
        eval_future = self._eval_future
        eval_future_was_pending = eval_future is not None and not eval_future.done()
        for env in self.eval_env_list:
            request_stop = get_env_attr(env, "request_stop")
            if request_stop is not None:
                try:
                    if isinstance(env, SyncEnvClient):
                        await asyncio.to_thread(request_stop)
                    else:
                        request_stop()
                except BaseException as exc:
                    if first_error is None:
                        first_error = exc
        for task in list(self._active_proxy_eval_tasks.values()):
            if not task.done():
                task.cancel()
        try:
            if eval_future is not None:
                await asyncio.wait([eval_future])
                if eval_future_was_pending and not eval_future.cancelled():
                    eval_exc = eval_future.exception()
                    if (
                        eval_exc is not None
                        and not isinstance(eval_exc, KeyboardInterrupt)
                        and first_error is None
                    ):
                        first_error = eval_exc
        finally:
            for env in self.eval_env_list:
                close = (
                    env.close_env
                    if isinstance(env, SyncEnvClient)
                    else getattr(env, "close", None)
                )
                if close is not None:
                    try:
                        close()
                    except BaseException as exc:
                        if first_error is None:
                            first_error = exc
        if first_error is not None:
            raise first_error
        self.log_info("Evaluation environments closed.")

    def _close_env_clients(self) -> None:
        """Close owned train and eval environment clients and managed servers idempotently."""
        for env in (*self.env_list, *self.eval_env_list):
            self._close_env_safely(env)
        for root in list(self._root_env_clients or ()):
            self._close_env_safely(root)
        if self._root_env_clients is not None:
            self._root_env_clients.clear()
        self.env_list.clear()
        self.eval_env_list.clear()

    def _shutdown(self, unregister: bool = True) -> None:
        """Release remote allocations and shut down owned EnvServers before worker teardown."""
        self._close_env_clients()


class EnvWorker(Worker, EmbodiedEnvCore):
    """Distributed environment worker for embodied training and evaluation.

    Owns one or more simulator or real-world environment instances per rank.
    Steps environments with actions from rollout workers, applies optional
    reward models or wrappers, and streams observations and transitions over
    channels.
    """

    def __init__(self, cfg: DictConfig):
        Worker.__init__(self)
        placement = EmbodiedComponentPlacement(cfg, Cluster())
        EmbodiedEnvCore.__init__(
            self,
            cfg,
            rank=self._rank,
            world_size=self._world_size,
            cluster_node_rank=self._cluster_node_rank,
            group_name=self._group_name,
            placement=placement,
            logger=self._logger,
            torch_platform=self.torch_platform,
            torch_device_type=self.torch_device_type,
            worker_info=self._worker_info,
        )

    def set_global_step(self, global_step: int) -> None:
        return EmbodiedEnvCore.set_global_step(self, global_step)

    def init_worker(self):
        return EmbodiedEnvCore.init_worker(self)

    def update_env_cfg(self):
        return EmbodiedEnvCore.update_env_cfg(self)

    @Worker.timer("env_interact_step")
    def env_interact_step(
        self, chunk_actions: torch.Tensor, stage_id: int
    ) -> tuple[EnvOutput, dict[str, Any], dict[str, Any]]:
        return EmbodiedEnvCore.env_interact_step(self, chunk_actions, stage_id)

    def env_evaluate_step(
        self, raw_actions: torch.Tensor, stage_id: int
    ) -> tuple[EnvOutput, dict[str, Any]]:
        return EmbodiedEnvCore.env_evaluate_step(self, raw_actions, stage_id)

    def finish_rollout(self, mode="train"):
        return EmbodiedEnvCore.finish_rollout(self, mode=mode)

    @Worker.timer("get_reward_model_output")
    def get_reward_model_output(
        self,
        env_output: EnvOutput,
        send_channel: Channel,
        recv_channel: Channel,
        stage_id: int | None = None,
        last_run: bool = False,
        last_obs_list: list[Any] | None = None,
    ):
        return EmbodiedEnvCore.get_reward_model_output(
            self,
            env_output,
            send_channel,
            recv_channel,
            stage_id=stage_id,
            last_run=last_run,
            last_obs_list=last_obs_list,
        )

    @Worker.timer("env/bootstrap_step")
    def bootstrap_step(self) -> list[EnvOutput]:
        return EmbodiedEnvCore.bootstrap_step(self)

    def prefetch_train_bootstrap(self, rollout_channel: Channel) -> None:
        return EmbodiedEnvCore.prefetch_train_bootstrap(self, rollout_channel)

    def store_last_obs_and_intervened_info(self, env_output_list: list[EnvOutput]):
        return EmbodiedEnvCore.store_last_obs_and_intervened_info(self, env_output_list)

    @Worker.timer("run_interact_once")
    async def _run_interact_once(
        self,
        input_channel: Channel,
        rollout_channel: Channel,
        reward_channel: Channel | None,
        *,
        cooperative_yield: bool,
    ):
        return await EmbodiedEnvCore._run_interact_once(
            self,
            input_channel,
            rollout_channel,
            reward_channel,
            cooperative_yield=cooperative_yield,
        )

    def set_session_proxy(self, session_proxy: Any) -> None:
        return EmbodiedEnvCore.set_session_proxy(self, session_proxy)

    async def close_session_proxy(self) -> None:
        return await EmbodiedEnvCore.close_session_proxy(self)

    @Worker.timer("interact")
    async def interact(
        self,
        input_channel: Channel,
        rollout_channel: Channel,
        reward_channel: Channel | None,
    ):
        return await EmbodiedEnvCore.interact(
            self, input_channel, rollout_channel, reward_channel
        )

    def supports_cooperative_stop(self) -> bool:
        return EmbodiedEnvCore.supports_cooperative_stop(self)

    @Worker.timer("evaluate")
    async def evaluate(
        self,
        input_channel: Channel | None = None,
        rollout_channel: Channel | None = None,
    ):
        return await EmbodiedEnvCore.evaluate(self, input_channel, rollout_channel)

    def finalize_eval_results(
        self, env_results: list[dict | None], step: int | None = None
    ) -> tuple[dict[str, float], str | None] | None:
        return EmbodiedEnvCore.finalize_eval_results(self, env_results, step=step)

    async def close_eval_envs(self) -> None:
        return await EmbodiedEnvCore.close_eval_envs(self)

    def _shutdown(self, unregister: bool = True) -> None:
        """Release remote allocations and shut down owned EnvServers before worker teardown."""
        self._close_env_clients()
        super()._shutdown(unregister=unregister)
