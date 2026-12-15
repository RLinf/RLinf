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

import asyncio
import logging
import os
import time
import typing
from typing import Optional, Union

from omegaconf.dictconfig import DictConfig
from torch.utils.data import Dataset
from tqdm import tqdm

from rlinf.elastic import RolloutScaler, RolloutScaleRequest
from rlinf.elastic.rollout_scaler import without_failover
from rlinf.runners.agent_runner import AgentRunner
from rlinf.scheduler import Channel, Cluster
from rlinf.scheduler import WorkerGroupFuncResult as Handle
from rlinf.utils.metric_utils import aggregate_agent_metrics
from rlinf.utils.placement import ModelParallelComponentPlacement
from rlinf.utils.runner_utils import check_progress, cleanup_old_checkpoints
from rlinf.workers.agent.agent_loop import AgentLoopWorker
from rlinf.workers.agent.tool_worker import ToolWorker, ToolWorkerInfo
from rlinf.workers.reward.reward_worker import RewardWorker
from rlinf.workers.rollout.session_server.payload import create_payload_channels
from rlinf.workers.rollout_buffer.rollout_buffer_worker import RolloutBufferWorker

if typing.TYPE_CHECKING:
    # Type checking only: keeps backend-specific dependencies (megatron,
    # fastapi, uvicorn, sglang, vllm) out of module import time.
    from rlinf.workers.actor.fsdp_actor_worker import FSDPActor
    from rlinf.workers.actor.megatron_actor_worker import MegatronActor
    from rlinf.workers.inference.megatron_inference_worker import MegatronInference
    from rlinf.workers.rollout.session_server.proxy import SessionProxy
    from rlinf.workers.rollout.session_server.server_worker import SessionServerGroup
    from rlinf.workers.rollout.sglang.router_worker import SGLangRouterWorker
    from rlinf.workers.rollout.sglang.sglang_worker import SGLangWorker
    from rlinf.workers.rollout.vllm.vllm_worker import VLLMWorker

logging.getLogger().setLevel(logging.INFO)


class AsyncAgentRunner(AgentRunner):
    """Agent runner where rollout and training overlap across steps.

    The agent loop runs continuously (see `run_agentloop_rollout_continuously`)
    and the rollout engine is paused only around each weight sync, so data for
    the next step is generated while the actor trains on the current step. A
    `RolloutBufferWorker` owns admission, buffering and release: it issues
    prompts from its own dataloader while the rollout capacity and the buffer
    allow, and releases the oldest finished groups when the runner asks for
    a batch.

    With `session_server` the data plane changes: the agent loop generates
    through a `SessionProxy` against the session server group, which forwards
    to the engines through the router and writes the payload itself, so no
    `rollout_serverless` loop runs and the buffer worker and actor consume
    payload channels instead of inline results.
    """

    def __init__(
        self,
        cfg: DictConfig,
        placement: ModelParallelComponentPlacement,
        train_dataset: Dataset,
        val_dataset: Optional[Dataset],
        rollout: Union["SGLangWorker", "VLLMWorker"],
        inference: Optional["MegatronInference"],
        actor: Union["MegatronActor", "FSDPActor"],
        reward: Optional[RewardWorker],
        agent_loop: AgentLoopWorker,
        rollout_buffer: RolloutBufferWorker,
        tool_workers: dict[ToolWorker, ToolWorkerInfo] = {},
        solid_rollouts: dict[str, Union["SGLangWorker", "VLLMWorker"]] = {},
        session_server: Optional["SessionServerGroup"] = None,
        session_router: Optional["SGLangRouterWorker"] = None,
        cluster: Optional[Cluster] = None,
    ):
        assert placement.is_disaggregated, (
            "AsyncAgentRunner: rollout and actor must be deployed "
            "separately (disaggregated placement); with a shared placement "
            "the runner does not manage weight offload / onload."
        )
        assert reward is None, (
            "AsyncAgentRunner: reward workers are invoked once per training "
            "step by the synchronous runner and are not supported here; "
            "group filtering runs in the RolloutBufferWorker instead."
        )
        assert not cfg.algorithm.recompute_logprobs, (
            "AsyncAgentRunner: recompute_logprobs requires the actor to "
            "double as the inference engine, which is not supported here."
        )
        super().__init__(
            cfg,
            placement,
            train_dataset,
            val_dataset,
            rollout,
            inference,
            actor,
            reward,
            agent_loop,
            tool_workers,
            solid_rollouts,
        )
        self.rollout_buffer = rollout_buffer
        self.pause_mode = cfg.rollout.pause_mode
        # With the session server: the entry script (which owns placement)
        # launches a single multi-rank SessionServerGroup plus the router
        # group. Per-rank payload channels are created on each rank's node
        # during _start_session_servers.
        self._session_server = session_server
        self._session_router = session_router
        self._session_payload_channels: list[list[Channel]] = []
        # Per-rank wait_until_stopped() handles, filled by
        # _start_session_servers and watched by _wait_actor for server death.
        # One handle per rank ensures a single rank failure surfaces
        # immediately instead of waiting for all ranks in ray.get().
        self._session_serve_handles: list[Handle] = []
        # Per-group agent metrics arrive here from the continuous agent loop.
        self.agent_metric_channel = Channel.create("AgentMetric")
        # Finished groups from the agent loop arrive here and are buffered
        # by the rollout buffer worker before reaching the actor.
        self.agent_output_channel = Channel.create("AgentOutput")
        # Weight version each rollout instance has loaded; versions are
        # reported to the buffer worker, which admits prompts against the
        # minimum.
        self._rollout_loaded_versions: dict[int, int] = dict.fromkeys(
            range(self.component_placement.rollout_num_model_instances),
            self.global_steps,
        )
        # Dynamic rollout scaling controller (enabled whenever the HTTP router
        # path is active; watches an optional out-of-band control file when
        # configured and also exposes direct programmatic scale-out / scale-in).
        self._rollout_scaler: Optional[RolloutScaler] = None
        if self._session_router is not None:
            control_file = cfg.runner.get("rollout_scale_control_file", None)
            if control_file is None and cfg.runner.get(
                "enable_dynamic_rollout_scaling", False
            ):
                control_file = os.path.join(
                    cfg.runner.output_dir,
                    cfg.runner.experiment_name,
                    "rollout_scale_control.json",
                )
            self._rollout_scaler = RolloutScaler(
                self,
                cluster=cluster,
                control_file=control_file,
            )

    def request_rollout_scale_out(
        self,
        hardware_ranks: list[list[int]],
        *,
        node_group: Optional[str | list[str]] = None,
        max_inflight_groups: Optional[int] = None,
        max_buffered_groups: Optional[int] = None,
        request_id: Optional[str] = None,
    ) -> dict:
        """Dynamically add new rollout instances without restarting training.

        Spawns the new rollout workers immediately and warms up SGLang in the
        background; once ready, the new instances are atomically synced to the
        latest policy weights and registered with :class:`SGLangRouterWorker`
        during the next weight-sync window.
        """
        if self._rollout_scaler is None:
            raise RuntimeError(
                "Dynamic rollout scaling requires session_server with SGLangRouterWorker."
            )
        req_kwargs: dict = {
            "action": "scale_out",
            "hardware_ranks": hardware_ranks,
            "node_group": node_group,
            "max_inflight_groups": max_inflight_groups,
            "max_buffered_groups": max_buffered_groups,
        }
        if request_id is not None:
            req_kwargs["request_id"] = request_id
        return self._rollout_scaler.submit_request(RolloutScaleRequest(**req_kwargs))

    def request_rollout_scale_in(
        self,
        instance_ids: list[int],
        *,
        max_inflight_groups: Optional[int] = None,
        max_buffered_groups: Optional[int] = None,
        drain_timeout_s: float = 30.0,
        request_id: Optional[str] = None,
    ) -> dict:
        """Queue removal of active rollout instances at the next step boundary."""
        if self._rollout_scaler is None:
            raise RuntimeError(
                "Dynamic rollout scaling requires session_server with SGLangRouterWorker."
            )
        req_kwargs: dict = {
            "action": "scale_in",
            "instance_ids": instance_ids,
            "drain_timeout_s": drain_timeout_s,
            "max_inflight_groups": max_inflight_groups,
            "max_buffered_groups": max_buffered_groups,
        }
        if request_id is not None:
            req_kwargs["request_id"] = request_id
        return self._rollout_scaler.submit_request(RolloutScaleRequest(**req_kwargs))

    def get_rollout_scaling_status(self) -> dict:
        """Return the current dynamic rollout scaling status snapshot."""
        if self._rollout_scaler is None:
            return {"enabled": False, "active_instances": []}
        return self._rollout_scaler.get_status()

    def _poll_rollout_scaling(self, *, force: bool = False) -> None:
        scaler = getattr(self, "_rollout_scaler", None)
        if scaler is not None:
            scaler.poll(force=force)

    def _rollout_target(self, instance_ids: Optional[set[int]]):
        """The rollout group restricted to `instance_ids` (None = all).

        `execute_on` applies to exactly one remote call and takes worker
        ranks, so callers must take a fresh target for each call and this
        helper converts instance ids to their entry-process ranks first.
        """
        if instance_ids is None:
            return self.rollout
        ranks = sorted(
            instance_id * self.component_placement.rollout_nnodes_per_model_instance
            for instance_id in instance_ids
        )
        return self.rollout.execute_on(*ranks)

    def _sync_weights_for_instances(
        self,
        version: int,
        instance_ids: Optional[set[int]] = None,
        pause_generation: bool = True,
    ):
        """Pause generation, sync actor weights to rollout, then resume.

        Order: pause -> transfer (actor pushes, rollout pulls with `version`,
        actor drops the reshard buffers) -> continue. `instance_ids` selects
        the rollout instances to sync; pause and continue target the same
        ones. `pause_generation=False` skips the pause/continue pair: before
        the rollout serverless loop starts there is no generation to pause.

        When dynamic rollout scaling has pending scale-in requests or warmed-up
        scale-out instances ready for promotion, they are applied atomically in
        this sync window without disrupting already-running rollout instances.
        """
        assert instance_ids is None, (
            "Syncing a subset of rollout instances is not supported: the "
            "actor pushes the weights to every rollout instance in one "
            "sync_model_to_rollout call, so a subset sync needs the actor "
            "side to change first."
        )
        scaler = getattr(self, "_rollout_scaler", None)
        ready_scale_outs = []
        if scaler is not None and pause_generation:
            scaler.poll(force=True)
            scaler.apply_pending_scale_ins()
            ready_scale_outs = scaler.pop_ready_scale_outs()

        active_ids = set(self._rollout_loaded_versions)
        promoted_ids = {
            inst_id for item in ready_scale_outs for inst_id in item.instance_ids
        }
        use_explicit_targets = scaler is not None and (
            bool(ready_scale_outs)
            or scaler.has_pending_scale_outs
            or active_ids
            != set(range(self.component_placement.rollout_num_model_instances))
        )

        pause_target_ids = active_ids if use_explicit_targets else None
        sync_target_ids = (active_ids | promoted_ids) if use_explicit_targets else None

        if pause_generation and (pause_target_ids is None or pause_target_ids):
            with self.timer("sync/pause"):
                self._rollout_target(pause_target_ids).pause_generation(
                    self.pause_mode
                ).wait()

        actor_targets_added = False
        actor_sync_handle: Optional[Handle] = None
        try:
            if ready_scale_outs:
                merged_additions = scaler.merge_actor_additions(ready_scale_outs)
                with without_failover(self.actor) as actor_wg:
                    actor_wg.add_rollout_weight_dst_ranks(merged_additions).wait()
                actor_targets_added = True

            with self.timer("sync/transfer"):
                if ready_scale_outs:
                    with without_failover(self.actor) as actor_wg:
                        actor_sync_handle = actor_wg.sync_model_to_rollout()
                    with without_failover(
                        self._rollout_target(sync_target_ids)
                    ) as rollout_target:
                        rollout_sync_handle = rollout_target.sync_model_from_actor(
                            version=version
                        )
                else:
                    actor_sync_handle = self.actor.sync_model_to_rollout()
                    rollout_sync_handle = self._rollout_target(
                        sync_target_ids
                    ).sync_model_from_actor(version=version)
                rollout_sync_handle.wait()
                actor_sync_handle.wait()
                self.actor.del_reshard_state_dict().wait()
        except BaseException as exc:
            if ready_scale_outs and scaler is not None:
                detach_actor = actor_targets_added and (
                    actor_sync_handle is None or actor_sync_handle.done()
                )
                scaler.rollback_promoted_scale_outs(
                    ready_scale_outs, exc, detach_actor=detach_actor
                )
            raise

        if pause_generation and (pause_target_ids is None or pause_target_ids):
            with self.timer("sync/continue"):
                self._rollout_target(pause_target_ids).continue_generation().wait()

        for instance_id in self._synced_instances(
            active_ids if use_explicit_targets else instance_ids
        ):
            self._rollout_loaded_versions[instance_id] = version

        if ready_scale_outs and scaler is not None:
            scaler.finalize_promoted_scale_outs(ready_scale_outs, version=version)

    def _synced_instances(self, instance_ids: Optional[set[int]]) -> set[int]:
        """The instance ids a sync with `instance_ids` covers (None = all)."""
        if instance_ids is None:
            return set(self._rollout_loaded_versions)
        return instance_ids

    def _start_session_servers(self) -> Optional["SessionProxy"]:
        """Initialize the session server group, attach the router, and start serving.

        Runs once the rollout engines are up: initializes ``AgenticEntry`` on
        every rank, creates per-rank local-node payload channels, registers
        every rollout instance with the router, starts non-blocking serving,
        attaches the liveness monitor handle, and returns the serializable
        :class:`SessionProxy` for the agent loop.
        """
        if self._session_server is None:
            return None
        from rlinf.workers.rollout.sglang import attach_workers_to_router

        self._session_server.init_worker().wait()
        node_ranks = self._session_server.get_node_rank().wait()
        persist_dir = self.cfg.rollout_buffer.get("persist_dir", None)
        persist_shared_fs = bool(self.cfg.rollout_buffer.get("persist_shared_fs", True))
        self._session_payload_channels = [
            create_payload_channels(
                f"SessionPayload-{server_index}",
                num_shards=self.cfg.session_server.payload_shards,
                node_rank=node_rank,
                persist_dir=persist_dir,
                shared_storage=persist_shared_fs,
            )
            for server_index, node_rank in enumerate(node_ranks)
        ]
        router_url = attach_workers_to_router(
            self._session_router, self.rollout, init_router=True
        )
        if getattr(self, "_rollout_scaler", None) is not None:
            instance_urls = [
                url for url in self.rollout.get_server_url().wait() if url is not None
            ]
            self._rollout_scaler.register_initial_urls(instance_urls)
        self._session_server.serve(
            router_url,
            self.agent_output_channel,
            self._session_payload_channels,
        ).wait()
        self._session_serve_handles = [
            self._session_server.execute_on(rank).wait_until_stopped()
            for rank in range(len(node_ranks))
        ]
        return self._session_server.get_proxy()

    def _wait_actor(
        self,
        actor_handle: Handle,
        watched_handles: list[Handle],
        *,
        transient_handles: Optional[list[Handle]] = None,
    ):
        """Wait for the actor while watching the resident loops for death.

        If the agent loop or a rollout serverless loop exits (normally or
        with an error) while the actor is still waiting for data, the actor
        would hang forever - poll them and surface the failure immediately.
        ``transient_handles`` (such as ``release_batch``) are expected to finish
        normally; their exceptions are surfaced immediately via ``wait()``.
        """
        pending_transient = list(transient_handles or ())
        while not actor_handle.done():
            for handle in watched_handles:
                if handle.done():
                    handle.wait()
                    raise RuntimeError(
                        f"Watched resident worker "
                        f"({getattr(handle, '_func_name', 'unknown')}) exited "
                        "unexpectedly while waiting for actor training."
                    )
            still_running: list[Handle] = []
            for handle in pending_transient:
                if handle.done():
                    handle.wait()
                else:
                    still_running.append(handle)
            pending_transient = still_running
            self._poll_rollout_scaling()
            time.sleep(0.1)
        result = actor_handle.wait()
        for handle in pending_transient:
            handle.wait()
        return result

    def get_agent_metrics(self) -> dict:
        """Drain and aggregate the agent metrics accumulated since the last call.

        Drains `agent_metric_channel` with `get_nowait()` until
        `asyncio.QueueEmpty` and aggregates, in one pass, the records whose
        bucket key is None. The key is reserved for grouping agent metrics by
        the weight version that generated the group; the agent loop always
        sets it to None.
        """
        metrics_list: list[dict] = []
        while True:
            try:
                record = self.agent_metric_channel.get_nowait()
            except asyncio.QueueEmpty:
                break
            if record["bucket"] is None:
                metrics_list.append(record["metrics"])
        return aggregate_agent_metrics(metrics_list)

    def _save_checkpoint(self):
        """Save the actor first and the buffer worker's dataloader last.

        `data/data.pt` written by the buffer worker is the completeness
        marker auto resume checks for, so it must exist only after the
        actor checkpoint has landed.
        """
        base_output_dir = os.path.join(
            self.cfg.runner.output_dir,
            self.cfg.runner.experiment_name,
            f"checkpoints/global_step_{self.global_steps}",
        )

        # actor
        actor_save_path = os.path.join(base_output_dir, "actor")
        self.actor.save_checkpoint(actor_save_path, self.global_steps).wait()

        # data (dataloader state of the rollout buffer worker)
        data_save_path = os.path.join(base_output_dir, "data")
        self.rollout_buffer.save_checkpoint(data_save_path).wait()

        cleanup_old_checkpoints(
            os.path.dirname(base_output_dir),
            self.cfg.runner.get("max_ckpt_to_keep", None),
            keep_steps={self.global_steps},
        )

    def _load_buffer_checkpoint(self):
        """Hand the resume directory to the buffer worker.

        Overrides the base runner's dataloader restore: this runner's own
        train_dataloader only sizes `max_steps` and is never iterated or
        checkpointed; the buffer worker's dataloader is the live one.
        """
        if self.cfg.runner.resume_dir is None:
            return
        self.rollout_buffer.load_checkpoint(
            os.path.join(self.cfg.runner.resume_dir, "data"),
            start_step=self.global_steps,
        ).wait()

    def _load_dataloader_checkpoint(self):
        """Override base dataloader restore: the buffer worker owns the live dataloader."""
        self._load_buffer_checkpoint()

    def init_actor_critic_workers(self):
        super().init_actor_critic_workers()

    def run(self):
        if self.global_steps >= self.max_steps:
            # epoch done
            self._stop_rollouts()
            return

        global_pbar = tqdm(
            initial=self.global_steps,
            total=self.max_steps,
            desc="Global Step",
            ncols=620,
        )

        self.run_timer.start_time()

        # First weight sync, with the version at the resume point. No
        # pause/continue: neither the rollout serverless loop nor the
        # session servers have started yet, so there is no generation to
        # pause. Its timing is discarded so it does not add to the first
        # step's.
        self._sync_weights_for_instances(
            version=self.global_steps, pause_generation=False
        )
        self.rollout_buffer.set_loaded_versions(self._rollout_loaded_versions).wait()
        self._push_loaded_versions_to_session_servers()
        self.timer.consume_durations()

        # The session server keeps the rollout workers off the data
        # plane: the engines serve the session servers over HTTP, so no
        # rollout_serverless loop runs and the serve handles replace its
        # handle in _wait_actor.
        rollout_handle: Optional[Handle] = None
        if self._session_server is None:
            rollout_handle = self.rollout.rollout_serverless(
                self.generate_input_channel, self.generate_output_channel
            )
        payload_channels = [
            channel
            for server_channels in self._session_payload_channels
            for channel in server_channels
        ]
        for solid_rollout_name, solid_rollout in self.solid_rollouts.items():
            solid_rollout.rollout_serverless(
                self.solid_generate_input_channels[solid_rollout_name],
                self.generate_output_channel,
            )
        for tool_worker in self.tool_workers:
            tool_worker.start_server()

        agent_handle: Optional[Handle] = None
        buffer_handle: Optional[Handle] = None
        stopped_residents = False
        stopped_rollouts = False
        try:
            agent_handle = self.agent_loop.run_agentloop_rollout_continuously(
                input_channel=self.dataloader_channel,
                output_channel=self.agent_output_channel,
                agent_metric_channel=self.agent_metric_channel,
            )
            buffer_handle = self.rollout_buffer.run_continuously(
                agent_output_channel=self.agent_output_channel,
                dataloader_channel=self.dataloader_channel,
                rollout_channel=self.rollout_channel,
                payload_channels=payload_channels,
            )
            while self.global_steps < self.max_steps:
                with self.timer("step"):
                    # The buffer worker releases the oldest finished
                    # groups as soon as they form a batch; poll its handle
                    # inside _wait_actor so any drop-limit or channel error
                    # surfaces immediately instead of stalling the actor.
                    release_handle = self.rollout_buffer.release_batch(
                        version=self.global_steps
                    )

                    actor_handle: Handle = self.actor.run_training(
                        input_channel=self.rollout_channel,
                        version=self.global_steps,
                        payload_channels=payload_channels,
                    )
                    step_start = time.perf_counter()
                    if self._session_server is None:
                        watched_handles = [agent_handle, buffer_handle, rollout_handle]
                    else:
                        # The per-rank liveness handles replace the rollout
                        # serverless handle: any dead session server must end
                        # the run immediately.
                        watched_handles = [
                            agent_handle,
                            buffer_handle,
                            *self._session_serve_handles,
                        ]
                    metrics = self._wait_actor(
                        actor_handle,
                        watched_handles,
                        transient_handles=[release_handle],
                    )
                    actor_wait_time = time.perf_counter() - step_start

                    actor_rollout_metrics = metrics[0][0]
                    actor_training_metrics = metrics[0][1]
                    self.global_steps += 1

                    # Agent loop idle time since the last step, sampled while
                    # the sync has not yet replaced any rollout weights.
                    idle_stats_list = self.agent_loop.pop_idle_stats().wait()
                    agent_loop_idle_ratios = [
                        idle_seconds / window_seconds
                        for idle_seconds, window_seconds in idle_stats_list
                        if window_seconds > 0
                    ]
                    with self.timer("sync_weights"):
                        num_inflight = self.agent_loop.num_inflight_groups().wait()
                        # The buffer is a single-worker group; wait() returns
                        # one result per worker.
                        buffer_metrics = self.rollout_buffer.get_metrics().wait()[0]
                        self._sync_weights_for_instances(
                            version=self.global_steps,
                        )
                        self.rollout_buffer.set_loaded_versions(
                            self._rollout_loaded_versions
                        ).wait()
                        self._push_loaded_versions_to_session_servers()
                    # Called every step: the session server expires its
                    # discard records on this call, and its metrics join
                    # the step's rollout metrics. Every server-side value
                    # is a count, a total, or the pending-bytes gauge, so
                    # they are summed across servers and the average
                    # forward time is derived from the summed totals. The
                    # counts cover this step's window (get_metrics drains
                    # them), so forward_time_avg_s is the step's average
                    # forward time.
                    session_server_metrics: dict = {}
                    if self._session_server is not None:
                        per_server_metrics = self._session_server.get_metrics().wait()
                        session_server_metrics = {
                            key: sum(metrics[key] for metrics in per_server_metrics)
                            for key in per_server_metrics[0]
                        }
                        forward_count = session_server_metrics[
                            "session_server/forward_count"
                        ]
                        forward_time_total_s = session_server_metrics[
                            "session_server/forward_time_total_s"
                        ]
                        if forward_count:
                            session_server_metrics[
                                "session_server/forward_time_avg_s"
                            ] = forward_time_total_s / forward_count

                    run_time_exceeded = self.run_timer.is_finished()
                    _, save_model, is_train_end = check_progress(
                        self.global_steps,
                        self.max_steps,
                        self.cfg.runner.val_check_interval,
                        self.cfg.runner.save_interval,
                        1.0,
                        run_time_exceeded=run_time_exceeded,
                    )

                    if save_model:
                        self._save_checkpoint()

                time_metrics = self.timer.consume_durations()
                time_metrics["training"] = actor_handle.consume_duration()
                # Wall-clock wait minus the actor's training time: how long
                # the actor spent waiting for rollout data. The synchronous
                # runner's time/rollout has no source here.
                time_metrics["wait_data"] = actor_wait_time - time_metrics["training"]
                logging_steps = (
                    self.global_steps - 1
                ) * self.cfg.algorithm.n_minibatches
                log_time_metrics = {f"time/{k}": v for k, v in time_metrics.items()}

                # Agent metrics of the groups completed since the last drain.
                agent_metrics = self.get_agent_metrics()

                self.metric_logger.log(agent_metrics, logging_steps)
                self.metric_logger.log(log_time_metrics, logging_steps)
                rollout_metrics = {
                    f"rollout/{k}": v for k, v in (actor_rollout_metrics or {}).items()
                }
                if agent_loop_idle_ratios:
                    rollout_metrics["rollout/agent_loop_idle_ratio"] = sum(
                        agent_loop_idle_ratios
                    ) / len(agent_loop_idle_ratios)
                rollout_metrics["rollout/inflight_groups"] = sum(num_inflight)
                rollout_metrics["rollout/buffer/size"] = buffer_metrics["size"]
                rollout_metrics["rollout/buffer/inflight_groups"] = buffer_metrics[
                    "inflight_groups"
                ]
                rollout_metrics["rollout/buffer/inflight_group_limit"] = buffer_metrics[
                    "inflight_group_limit"
                ]
                rollout_metrics["rollout/buffer/issued_groups"] = buffer_metrics[
                    "issued_groups"
                ]
                rollout_metrics["rollout/buffer/batch_issue_versions"] = buffer_metrics[
                    "batch_issue_versions"
                ]
                rollout_metrics["rollout/buffer/batch_oldest_issue_version_ratio"] = (
                    buffer_metrics["batch_oldest_issue_version_ratio"]
                )
                # Admission-blocked time, as a fraction of the step window,
                # split by the condition that held when admission re-checked.
                rollout_metrics["rollout/buffer/admission_wait_buffer_full"] = (
                    buffer_metrics["admission_wait_buffer_full"]
                )
                rollout_metrics["rollout/buffer/admission_wait_inflight_limit"] = (
                    buffer_metrics["admission_wait_inflight_limit"]
                )
                rollout_metrics["rollout/buffer/dropped_groups"] = buffer_metrics[
                    "dropped_groups"
                ]
                for key, value in buffer_metrics.items():
                    # Per-reason drop counts arrive as dropped_{reason};
                    # the aggregate above already covered dropped_groups.
                    if key.startswith("dropped_") and key != "dropped_groups":
                        rollout_metrics[f"rollout/buffer/{key}"] = value
                rollout_metrics["rollout/buffer/repeatedly_dropped_prompts"] = (
                    buffer_metrics["repeatedly_dropped_prompts"]
                )
                loaded_versions = list(self._rollout_loaded_versions.values())
                rollout_metrics["rollout/loaded_version_min"] = min(loaded_versions)
                rollout_metrics["rollout/loaded_version_max"] = max(loaded_versions)
                rollout_metrics["rollout/active_instances"] = len(loaded_versions)
                # Queued payload state, summed over every payload channel.
                # With no leak this is at or slightly above the same
                # step's rollout/buffer/size (the difference: groups
                # whose metadata is still in flight to the buffer worker);
                # a gap that grows with steps is a payload leak.
                if self._session_payload_channels:
                    queued_groups = 0
                    queued_bytes = 0
                    for server_channels in self._session_payload_channels:
                        for channel in server_channels:
                            items, weight = channel.queued_summary()
                            queued_groups += items
                            queued_bytes += weight
                    rollout_metrics["rollout/session_server/payload_queued_groups"] = (
                        queued_groups
                    )
                    rollout_metrics["rollout/session_server/payload_queued_bytes"] = (
                        queued_bytes
                    )
                rollout_metrics.update(
                    {
                        f"rollout/{key}": value
                        for key, value in session_server_metrics.items()
                    }
                )
                self.metric_logger.log(rollout_metrics, logging_steps)
                for i in range(self.cfg.algorithm.n_minibatches):
                    training_metrics = {
                        f"train/{k}": v for k, v in actor_training_metrics[i].items()
                    }
                    self.metric_logger.log(training_metrics, logging_steps + i)

                logging_metrics = {f"{k}_time": v for k, v in time_metrics.items()}

                logging_metrics.update(agent_metrics)
                if actor_rollout_metrics is not None:
                    logging_metrics.update(actor_rollout_metrics)
                logging_metrics.update(actor_training_metrics[-1])

                global_pbar.set_postfix(logging_metrics, refresh=False)
                global_pbar.update(1)

                if is_train_end or run_time_exceeded:
                    # Exit only after this step's metrics are logged.
                    reason = (
                        f"Step limit given by max_steps={self.max_steps}"
                        if is_train_end
                        else f"Time limit given by run_timer={self.run_timer}"
                    )
                    logging.info(f"{reason} reached. Stopping run")
                    break

            # Normal exit: stop the buffer worker and the agent loop,
            # confirm both have exited, then stop the rollout engines.
            self._stop_resident_workers(agent_handle, buffer_handle)
            stopped_residents = True
            self._stop_rollouts()
            stopped_rollouts = True
        finally:
            # Failure path: stop any resident workers and rollout/session
            # servers not yet torn down. On failures these calls may
            # themselves raise; wrap them so the original error surfaces.
            if not stopped_residents:
                try:
                    self._stop_resident_workers(agent_handle, buffer_handle)
                except Exception as e:
                    logging.error(f"Stopping the resident workers failed: {e}")
            if not stopped_rollouts:
                try:
                    self._stop_rollouts()
                except Exception as e:
                    logging.error(f"Stopping rollouts failed: {e}")
            for tool_worker in self.tool_workers:
                try:
                    stop_handle = tool_worker.stop_server()
                    if stop_handle is not None and hasattr(stop_handle, "wait"):
                        stop_handle.wait()
                except Exception as e:
                    logging.error(f"Stopping a tool server failed: {e}")
            try:
                global_pbar.close()
            except Exception as e:
                logging.error(f"Closing the progress bar failed: {e}")
            self.metric_logger.finish()

    def _push_loaded_versions_to_session_servers(self):
        """Send the loaded versions to every session server rank.

        The session server records the minimum as the conservative
        `version_start` lower bound of the generates it forwards.
        """
        if self._session_server is not None:
            self._session_server.set_loaded_versions(
                self._rollout_loaded_versions
            ).wait()

    def _stop_resident_workers(
        self,
        agent_handle: Optional[Handle],
        buffer_handle: Optional[Handle],
    ):
        """Stop the agent loop and the buffer worker and await both exits."""
        self.agent_loop.stop().wait()
        self.rollout_buffer.stop().wait()
        if agent_handle is not None:
            agent_handle.wait()
            logging.info("Agent loop stopped")
        if buffer_handle is not None:
            buffer_handle.wait()
            logging.info("Rollout buffer worker stopped")

    def _stop_rollouts(self):
        """Stop the session server group, router, and rollout engines with error isolation.

        The session servers stop before the router: once serving has
        ended no request can be in flight through the router. The liveness
        handle is awaited so any fatal serving error surfaces here without
        skipping downstream teardown.
        """
        first_error: Optional[BaseException] = None
        if getattr(self, "_rollout_scaler", None) is not None:
            try:
                self._rollout_scaler.abort_pending_scale_outs()
            except BaseException as exc:
                logging.error(f"Failed aborting pending scale-outs: {exc!r}")
                first_error = exc
        if self._session_server is not None:
            try:
                self._session_server.stop().wait()
            except BaseException as exc:
                logging.error(f"Failed stopping session server: {exc!r}")
                if first_error is None:
                    first_error = exc
            serve_handles = list(self._session_serve_handles)
            self._session_serve_handles = []
            for serve_handle in serve_handles:
                try:
                    serve_handle.wait()
                except BaseException as exc:
                    logging.error(f"Session server exited with error: {exc!r}")
                    if first_error is None:
                        first_error = exc
            if self._session_router is not None:
                try:
                    self._session_router.stop().wait()
                except BaseException as exc:
                    logging.error(f"Failed stopping session router: {exc!r}")
                    if first_error is None:
                        first_error = exc
        try:
            super()._stop_rollouts()
        except BaseException as exc:
            if first_error is None:
                first_error = exc
        if first_error is not None:
            raise first_error
