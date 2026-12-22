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
import json
import logging
import os
import time
import typing
from typing import Any, Optional, Union

from omegaconf.dictconfig import DictConfig
from torch.utils.data import Dataset
from tqdm import tqdm

from rlinf.runners.agent_runner import AgentRunner
from rlinf.scheduler import Channel
from rlinf.scheduler import WorkerGroupFuncResult as Handle
from rlinf.utils.metric_utils import aggregate_agent_metrics
from rlinf.utils.placement import ModelParallelComponentPlacement
from rlinf.utils.runner_utils import check_progress
from rlinf.workers.agent.agent_loop import AgentLoopWorker
from rlinf.workers.agent.tool_worker import ToolWorker, ToolWorkerInfo
from rlinf.workers.reward.reward_worker import RewardWorker
from rlinf.workers.rollout.session_server.payload import create_payload_channels
from rlinf.workers.rollout_buffer.rollout_buffer_worker import RolloutBufferWorker

if typing.TYPE_CHECKING:
    # Type checking only: avoid importing Megatron/FastAPI/SGLang at module load time.
    from rlinf.workers.actor.megatron_actor_worker import MegatronActor
    from rlinf.workers.inference.megatron_inference_worker import MegatronInference
    from rlinf.workers.rollout.session_server.server_worker import SessionServerWorker
    from rlinf.workers.rollout.sglang.router_worker import SGLangRouterWorker
    from rlinf.workers.rollout.sglang.sglang_worker import SGLangWorker
    from rlinf.workers.rollout.vllm.vllm_worker import VLLMWorker

logging.getLogger().setLevel(logging.INFO)


def _resolve_session_server_node_rank(server: Any) -> Optional[int]:
    """Resolve the cluster node rank hosting rank 0 of a SessionServer group."""
    get_node_rank = getattr(server, "get_node_rank", None)
    if callable(get_node_rank):
        node_rank = get_node_rank(0)
        if node_rank is not None:
            return int(node_rank)
    placements = getattr(server, "_placements", None) or ()
    for placement in placements:
        if getattr(placement, "rank", None) == 0:
            node_rank = getattr(placement, "cluster_node_rank", None)
            if node_rank is not None:
                return int(node_rank)
    strategy = getattr(server, "_placement_strategy", None)
    cluster = getattr(server, "_cluster", None)
    if strategy is not None and cluster is not None:
        for placement in strategy.get_placement(
            cluster, getattr(server, "_isolate_gpu", True)
        ):
            if placement.rank == 0:
                return int(placement.cluster_node_rank)
    return None


class AsyncAgentRunner(AgentRunner):
    """Agent runner where rollout and training overlap across steps.

    The agent loop runs continuously (see `run_agentloop_rollout_continuously`)
    and the rollout engine is paused only around each weight sync, so data for
    the next step is generated while the actor trains on the current step. A
    `RolloutBufferWorker` owns admission, buffering and release: it issues
    prompts from its own dataloader while the rollout capacity and the buffer
    allow, and releases the oldest finished groups when the runner asks for
    a batch.

    With `session_servers` the data plane changes: the agent loop generates
    over HTTP against the session servers, which forward to the engines
    through the router and write the payload themselves, so no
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
        actor: "MegatronActor",
        reward: Optional[RewardWorker],
        agent_loop: AgentLoopWorker,
        rollout_buffer: RolloutBufferWorker,
        tool_workers: dict[ToolWorker, ToolWorkerInfo] = {},
        solid_rollouts: dict[str, Union["SGLangWorker", "VLLMWorker"]] = {},
        session_servers: Optional[list["SessionServerWorker"]] = None,
        session_router: Optional["SGLangRouterWorker"] = None,
    ):
        assert placement.is_disaggregated or getattr(
            placement, "is_collocated", False
        ), "AsyncAgentRunner requires collocated or disaggregated placement."
        assert reward is None, (
            "AsyncAgentRunner: reward workers are invoked once per training "
            "step by the synchronous runner and are not supported here; "
            "group filtering runs in the RolloutBufferWorker instead."
        )
        assert not (
            cfg.algorithm.recompute_logprobs
            and session_servers is not None
            and not getattr(placement, "is_collocated", False)
        ), (
            "AsyncAgentRunner: disaggregated recompute_logprobs is not supported with "
            "session_server enabled."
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
        self.is_collocated = placement.is_collocated
        self.rollout_buffer = rollout_buffer
        self.pause_mode = cfg.rollout.pause_mode
        # With the session server: the entry script (which owns placement)
        # launches one worker group per server instance plus the router
        # group. Each server gets its payload channels on its own node,
        # one process per shard.
        self._session_servers = session_servers
        self._session_router = session_router
        self._session_payload_channels: list[list[Channel]] = []
        if session_servers is not None:
            for server_index, server in enumerate(session_servers):
                self._session_payload_channels.append(
                    create_payload_channels(
                        f"SessionPayload-{server_index}",
                        num_shards=cfg.session_server.payload_shards,
                        producer=server,
                        node_rank=_resolve_session_server_node_rank(server),
                    )
                )
        # Resident serve() handles, filled by _start_session_servers and
        # watched by _wait_actor for session server death.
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
        self._rollout_paused: bool = False
        self._session_servers_paused: bool = False
        self._rollouts_stopped: bool = False

    def _rollout_target(self, instance_ids: Optional[set[int]]):
        """The rollout group restricted to `instance_ids` (None = all).

        `execute_on` applies to exactly one remote call and takes worker
        ranks, so callers must take a fresh target for each call and this
        helper converts instance ids to their entry-process ranks first.
        """
        if instance_ids is None:
            return self.rollout
        ranks = [
            instance_id * self.component_placement.rollout_nnodes_per_model_instance
            for instance_id in instance_ids
        ]
        return self.rollout.execute_on(*ranks)

    def _pause_session_servers(self) -> None:
        """Close the session-server forwarding gate so new bursts do not hit SGLang during pause."""
        if self._session_servers is None or getattr(
            self, "_session_servers_paused", False
        ):
            return
        handles = [
            server.pause_forwarding()
            for server in self._session_servers
            if hasattr(getattr(server, "_worker_cls", server), "pause_forwarding")
        ]
        for handle in handles:
            handle.wait()
        self._session_servers_paused = True

    def _resume_session_servers(self) -> None:
        """Re-open the session-server forwarding gate after weight sync completes."""
        if self._session_servers is None or not getattr(
            self, "_session_servers_paused", False
        ):
            return
        handles = [
            server.resume_forwarding()
            for server in self._session_servers
            if hasattr(getattr(server, "_worker_cls", server), "resume_forwarding")
        ]
        for handle in handles:
            handle.wait()
        self._session_servers_paused = False

    def _pause_and_offload_collocated(self) -> None:
        """Pause generation and release rollout GPU memory before actor training."""
        with self.timer("rollout/pause"):
            self._pause_session_servers()
            self.rollout.pause_generation(self.pause_mode).wait()
            self._rollout_paused = True
        with self.timer("rollout/offload"):
            self.rollout.offload_engine().wait()

    def _sync_weights_for_instances(
        self,
        version: int,
        instance_ids: Optional[set[int]] = None,
        pause_generation: bool = True,
    ):
        """Pause generation (if not already paused), sync actor weights, then resume.

        Order: pause (unless collocated training already paused rollout) ->
        transfer (actor pushes, rollout pulls with ``version``, actor drops
        reshard buffers, collocated rollout restores KV/CUDA graph) ->
        continue. ``pause_generation=False`` skips the pause/continue pair:
        before the rollout serverless loop or session servers start there is
        no generation to pause.
        """
        assert instance_ids is None, (
            "Syncing a subset of rollout instances is not supported: the "
            "actor pushes the weights to every rollout instance in one "
            "sync_model_to_rollout call, so a subset sync needs the actor "
            "side to change first."
        )
        if pause_generation and not self._rollout_paused:
            with self.timer("sync/pause"):
                self._rollout_target(instance_ids).pause_generation(
                    self.pause_mode
                ).wait()
                self._rollout_paused = True
        with self.timer("sync/transfer"):
            actor_sync_handle = self.actor.sync_model_to_rollout()
            self._rollout_target(instance_ids).sync_model_from_actor(
                version=version
            ).wait()
            actor_sync_handle.wait()
            self.actor.del_reshard_state_dict().wait()
            if self.is_collocated:
                self.rollout.onload_kv_cudagraph().wait()
        if pause_generation and self._rollout_paused:
            with self.timer("sync/continue"):
                self._rollout_target(instance_ids).continue_generation().wait()
                self._rollout_paused = False
        for instance_id in self._synced_instances(instance_ids):
            self._rollout_loaded_versions[instance_id] = version

    def _synced_instances(self, instance_ids: Optional[set[int]]) -> set[int]:
        """The instance ids a sync with `instance_ids` covers (None = all)."""
        if instance_ids is None:
            return set(self._rollout_loaded_versions)
        return instance_ids

    def _start_session_servers(
        self,
    ) -> tuple[Optional[list[str]], Optional[float], Optional[float]]:
        """Start the router, register the rollout instances, start serving.

        Runs once the rollout engines are up: the router comes up empty,
        every instance's entry URL is registered with it, and each session
        server starts serving behind the router's URL. The returned URLs
        go to the agent loop's transport, with the generate timeout and
        the keepalive (server keep-alive minus 1) for its HTTP client.
        """
        if self._session_servers is None:
            return None, None, None
        try:
            self._session_router.init_router().wait()
            instance_urls = [
                url for url in self.rollout.get_server_url().wait() if url is not None
            ]
            assert instance_urls, (
                "no rollout instance advertised a server URL: the session server "
                "requires rollout.sglang.backend_type 'server'."
            )
            for url in instance_urls:
                self._session_router.register_server(url).wait()
        except BaseException:
            if self.is_collocated:
                try:
                    self.rollout.offload_engine().wait()
                except Exception as offload_err:
                    logging.warning(
                        f"Rollout offload after router startup failure raised: {offload_err}"
                    )
            raise
        if self.is_collocated:
            self.rollout.offload_engine().wait()
        router_url = self._session_router.get_router_url().wait()[0]
        session_urls = []
        for server, payload_channels in zip(
            self._session_servers, self._session_payload_channels
        ):
            # serve is resident: dispatch it and hold the handle for
            # _wait_actor instead of waiting. Serving is awaited to listen
            # before the URL is handed out, so a startup failure (the
            # port is fixed per server) surfaces here.
            self._session_serve_handles.append(
                server.serve(router_url, self.agent_output_channel, payload_channels)
            )
            server.wait_until_serving().wait()
            session_urls.append(f"http://{server.get_server_address().wait()[0]}")
        session_cfg = self.cfg.session_server
        generate_timeouts = [float(session_cfg.generate_timeout_s)]
        generate_timeouts += [
            float(settings.generate_timeout_s)
            for settings in session_cfg.per_task.values()
        ]
        client_timeout_s = max(generate_timeouts) + float(
            session_cfg.payload_put_timeout_s
        )
        # Slack for the session server's own overhead between the router
        # response and returning to the client.
        client_timeout_s += 30.0
        # One second below the server's uvicorn keep-alive so the client
        # never reuses a connection the server is about to close (an
        # ECONNRESET race).
        keepalive_timeout_s = float(session_cfg.keep_alive_s) - 1.0
        return session_urls, client_timeout_s, keepalive_timeout_s

    def _wait_actor(
        self,
        actor_handle: Handle,
        watched_handles: list[Handle],
    ):
        """Wait for the actor while watching the resident loops for death.

        If the agent loop or a rollout serverless loop exits (normally or
        with an error) while the actor is still waiting for data, the actor
        would hang forever - poll them and surface the failure immediately.
        """
        while not actor_handle.done():
            for handle in watched_handles:
                if handle.done():
                    handle.wait()
            time.sleep(0.1)
        return actor_handle.wait()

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

    def _load_dataloader_checkpoint(self):
        self._load_buffer_checkpoint()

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
        run_wall_start = time.monotonic()
        cum_useful_s = 0.0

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
        if self._session_servers is None:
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
                if self._session_servers is None:
                    watched_handles = [agent_handle, buffer_handle, rollout_handle]
                else:
                    # The serve handles replace the rollout serverless
                    # handle: a dead session server must end the run.
                    watched_handles = [
                        agent_handle,
                        buffer_handle,
                        *self._session_serve_handles,
                    ]
                with self.timer("step"):
                    if self.is_collocated:
                        with self.timer("wait_data"):
                            release_handle = self.rollout_buffer.release_batch(
                                version=self.global_steps, wait_for_dispatch=True
                            )
                            self._wait_actor(release_handle, watched_handles)
                        prep_handle: Optional[Handle] = None
                        actor_cls = getattr(self.actor, "_worker_cls", self.actor)
                        if self.cfg.runner.get(
                            "overlap_actor_batch_prep", True
                        ) and hasattr(actor_cls, "prepare_step_batch"):
                            prep_handle = self.actor.prepare_step_batch(
                                input_channel=self.rollout_channel,
                                payload_channels=payload_channels,
                            )
                        self._pause_and_offload_collocated()
                        if prep_handle is not None:
                            with self.timer("actor_prep_wait"):
                                self._wait_actor(prep_handle, watched_handles)
                        actor_handle: Handle = self.actor.run_training(
                            input_channel=self.rollout_channel,
                            version=self.global_steps,
                            payload_channels=payload_channels,
                        )
                        metrics = self._wait_actor(actor_handle, watched_handles)
                        actor_wait_time = None
                    else:
                        # The buffer worker releases the oldest finished
                        # groups as soon as they form a batch; no need to
                        # wait for the release to land.
                        self.rollout_buffer.release_batch(version=self.global_steps)

                        actor_handle: Handle = self.actor.run_training(
                            input_channel=self.rollout_channel,
                            version=self.global_steps,
                            payload_channels=payload_channels,
                        )
                        step_start = time.perf_counter()
                        metrics = self._wait_actor(actor_handle, watched_handles)
                        actor_wait_time = time.perf_counter() - step_start

                    actor_rollout_metrics = metrics[0][0]
                    actor_training_metrics = metrics[0][1]
                    self.global_steps += 1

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

                    # Agent loop idle time since the last step, sampled while
                    # the sync has not yet replaced any rollout weights.
                    idle_stats_list = self.agent_loop.pop_idle_stats().wait()
                    agent_loop_idle_ratios = [
                        idle_seconds / window_seconds
                        for idle_seconds, window_seconds in idle_stats_list
                        if window_seconds > 0
                    ]
                    num_inflight = self.agent_loop.num_inflight_groups().wait()
                    # The buffer is a single-worker group; wait() returns
                    # one result per worker.
                    buffer_metrics = self.rollout_buffer.get_metrics().wait()[0]
                    if not (self.is_collocated and (is_train_end or run_time_exceeded)):
                        with self.timer("sync_weights"):
                            self._sync_weights_for_instances(
                                version=self.global_steps,
                            )
                            self.rollout_buffer.set_loaded_versions(
                                self._rollout_loaded_versions
                            ).wait()
                            self._push_loaded_versions_to_session_servers()
                            self._resume_session_servers()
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
                    if self._session_servers is not None:
                        per_server_metrics = [
                            server.get_metrics().wait()[0]
                            for server in self._session_servers
                        ]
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

                time_metrics = self.timer.consume_durations()
                time_metrics["training"] = actor_handle.consume_duration()
                if actor_wait_time is not None:
                    # Wall-clock wait minus the actor's training time: how long
                    # the actor spent waiting for rollout data. The synchronous
                    # runner's time/rollout has no source here.
                    time_metrics["wait_data"] = (
                        actor_wait_time - time_metrics["training"]
                    )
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
                for key in (
                    "inflight_group_limit",
                    "active_episodes",
                    "max_inflight_episodes",
                ):
                    if key in buffer_metrics:
                        rollout_metrics[f"rollout/buffer/{key}"] = buffer_metrics[key]
                rollout_metrics["rollout/buffer/issued_groups"] = buffer_metrics[
                    "issued_groups"
                ]
                rollout_metrics["rollout/buffer/batch_issue_versions"] = buffer_metrics[
                    "batch_issue_versions"
                ]
                rollout_metrics["rollout/buffer/batch_oldest_issue_version_ratio"] = (
                    buffer_metrics["batch_oldest_issue_version_ratio"]
                )
                rollout_metrics["rollout/buffer/dropped_groups"] = buffer_metrics[
                    "dropped_groups"
                ]
                for key in (
                    "received_groups",
                    "equal_reward_drop_rate",
                    "rpent_failure_rate",
                ):
                    rollout_metrics[f"rollout/buffer/{key}"] = buffer_metrics[key]
                for key, value in buffer_metrics.items():
                    # Per-reason drop counts arrive as dropped_{reason}, and
                    # multi-task buffer metrics arrive as batch_task_count/<env>,
                    # size/<env>, and inflight/<env>.
                    if (
                        key.startswith(
                            (
                                "admission_wait_",
                                "dropped_",
                                "batch_task_count/",
                                "size/",
                                "inflight/",
                                "active_episodes/",
                                "sampler/",
                                "ipw_unbiased_",
                                "equal_positive_drop_rate",
                                "equal_zero_drop_rate",
                            )
                        )
                        and key != "dropped_groups"
                    ):
                        rollout_metrics[f"rollout/buffer/{key}"] = value
                rollout_metrics["rollout/buffer/repeatedly_dropped_prompts"] = (
                    buffer_metrics["repeatedly_dropped_prompts"]
                )
                loaded_versions = list(self._rollout_loaded_versions.values())
                rollout_metrics["rollout/loaded_version_min"] = min(loaded_versions)
                rollout_metrics["rollout/loaded_version_max"] = max(loaded_versions)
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

                # M4 core infra KPI telemetry (real-time per step).
                m4_metrics: dict[str, float] = {}
                step_s = float(time_metrics.get("step", 0.0) or 0.0)
                wait_s = float(time_metrics.get("wait_data", 0.0) or 0.0)
                train_s = float(time_metrics.get("training", 0.0) or 0.0)
                rollout_gpus = max(int(self.component_placement.rollout_world_size), 1)
                actor_gpus = max(int(self.component_placement.actor_world_size), 1)
                total_train_toks, quad_seqlen_sum, resp_toks = (
                    self._sum_train_token_stats(actor_training_metrics)
                )
                if step_s > 0:
                    m4_metrics["m4/ettr"] = min(1.0, (wait_s + train_s) / step_s)
                cum_useful_s += wait_s + train_s
                cum_wall_s = max(time.monotonic() - run_wall_start, 1e-6)
                m4_metrics["m4/cum_useful_s"] = cum_useful_s
                m4_metrics["m4/cum_wall_s"] = cum_wall_s
                m4_metrics["m4/cum_compute_ratio"] = min(1.0, cum_useful_s / cum_wall_s)
                active_ep = buffer_metrics.get(
                    "active_episodes",
                    float(buffer_metrics.get("inflight_groups", 0))
                    * float(self.cfg.algorithm.get("group_size", 1)),
                )
                m4_metrics["m4/concurrent_traj_per_chip"] = (
                    float(active_ep) / rollout_gpus
                )
                completed_eps = float(agent_metrics.get("rpent/episodes", 0.0) or 0.0)
                if completed_eps <= 0:
                    completed_eps = float(
                        self.cfg.data.rollout_batch_size
                        + buffer_metrics.get("dropped_groups", 0)
                    ) * float(self.cfg.algorithm.get("group_size", 1))
                trained_eps = float(self.cfg.data.rollout_batch_size) * float(
                    self.cfg.algorithm.get("group_size", 1)
                )
                if step_s > 0:
                    m4_metrics["m4/traj_per_chip_per_min"] = (
                        completed_eps / rollout_gpus / (step_s / 60.0)
                    )
                    m4_metrics["m4/trained_traj_per_chip_per_min"] = (
                        trained_eps / rollout_gpus / (step_s / 60.0)
                    )
                if wait_s > 0:
                    m4_metrics["m4/traj_per_chip_per_min_rollout"] = (
                        completed_eps / rollout_gpus / (wait_s / 60.0)
                    )
                ss_prompt_toks = float(
                    session_server_metrics.get(
                        "session_server/prompt_tokens_total", 0.0
                    )
                    or 0.0
                )
                ss_cached_toks = float(
                    session_server_metrics.get(
                        "session_server/cached_tokens_total", 0.0
                    )
                    or 0.0
                )
                ss_output_toks = float(
                    session_server_metrics.get(
                        "session_server/output_tokens_total", 0.0
                    )
                    or 0.0
                )
                if ss_prompt_toks > 0 or ss_output_toks > 0:
                    io_toks = ss_prompt_toks + ss_output_toks
                    uncached_toks = (
                        max(0.0, ss_prompt_toks - ss_cached_toks) + ss_output_toks
                    )
                    if wait_s > 0:
                        m4_metrics["m4/rollout_tpm_per_chip_io"] = (
                            io_toks / rollout_gpus / (wait_s / 60.0)
                        )
                        m4_metrics["m4/rollout_tpm_per_chip_uncached"] = (
                            uncached_toks / rollout_gpus / (wait_s / 60.0)
                        )
                    if step_s > 0:
                        m4_metrics["m4/rollout_tpm_per_chip_io_step"] = (
                            io_toks / rollout_gpus / (step_s / 60.0)
                        )
                    if ss_prompt_toks > 0:
                        m4_metrics["m4/rollout_prefix_cache_hit_ratio"] = (
                            ss_cached_toks / ss_prompt_toks
                        )
                kept_groups = max(float(self.cfg.data.rollout_batch_size), 1.0)
                gen_groups = kept_groups + float(
                    buffer_metrics.get("dropped_groups", 0.0) or 0.0
                )
                gen_ratio = gen_groups / kept_groups
                if total_train_toks > 0:
                    est_rollout_new_toks = total_train_toks * gen_ratio
                    if wait_s > 0:
                        m4_metrics["m4/rollout_tpm_per_chip_new"] = (
                            est_rollout_new_toks / rollout_gpus / (wait_s / 60.0)
                        )
                    if step_s > 0:
                        m4_metrics["m4/rollout_tpm_per_chip_step"] = (
                            est_rollout_new_toks / rollout_gpus / (step_s / 60.0)
                        )
                    mfu_dims = self._resolve_mfu_model_dims()
                    if mfu_dims is not None:
                        m4_metrics.update(
                            self._compute_train_mfu_metrics(
                                mfu_dims=mfu_dims,
                                actor_training_metrics=actor_training_metrics,
                                total_train_toks=total_train_toks,
                                quad_seqlen_sum=quad_seqlen_sum,
                                resp_toks=resp_toks,
                                actor_gpus=actor_gpus,
                                train_s=train_s,
                            )
                        )
                if m4_metrics:
                    self.metric_logger.log(m4_metrics, logging_steps)

                logging_metrics = {f"{k}_time": v for k, v in time_metrics.items()}

                logging_metrics.update(agent_metrics)
                if actor_rollout_metrics is not None:
                    logging_metrics.update(actor_rollout_metrics)
                logging_metrics.update(actor_training_metrics[-1])

                global_pbar.set_postfix(logging_metrics, refresh=False)
                global_pbar.update(1)
                self._on_step_logged(
                    time_metrics=time_metrics,
                    agent_metrics=agent_metrics,
                    rollout_metrics=rollout_metrics,
                    actor_training_metrics=actor_training_metrics,
                )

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
            self._stop_rollouts()
        finally:
            # Failure path: stop the resident workers and tear down session
            # servers, router, and rollout engines best-effort so abnormal
            # exits never leave orphaned server processes or mask the root
            # exception.
            try:
                self._stop_resident_workers(agent_handle, buffer_handle)
            except Exception as e:
                logging.error(f"Stopping the resident workers failed: {e}")
            if not self._rollouts_stopped:
                try:
                    self._stop_rollouts(best_effort=True)
                except Exception as e:
                    logging.error(f"Stopping rollouts/session servers failed: {e}")
            for tool_worker in self.tool_workers:
                try:
                    tool_worker.stop_server()
                except Exception as e:
                    logging.error(f"Stopping a tool server failed: {e}")
            try:
                global_pbar.close()
            except Exception as e:
                logging.error(f"Closing the progress bar failed: {e}")
            self.metric_logger.finish()

    @staticmethod
    def _sum_train_token_stats(
        actor_training_metrics: Optional[list[dict]],
    ) -> tuple[float, float, float]:
        """Sum token and quadratic sequence-length stats across all minibatches."""
        metrics_seq = actor_training_metrics or ()
        total_train_toks = sum(
            float(m.get("actor/train_total_tokens", 0.0) or 0.0) for m in metrics_seq
        )
        quad_seqlen_sum = sum(
            float(m.get("actor/train_quad_seqlen_sum", 0.0) or 0.0) for m in metrics_seq
        )
        resp_toks = sum(
            float(m.get("actor/train_resp_tokens", 0.0) or 0.0) for m in metrics_seq
        )
        return total_train_toks, quad_seqlen_sum, resp_toks

    @staticmethod
    def _compute_train_mfu_metrics(
        *,
        mfu_dims: tuple[int, int, int, int, int, int, int, bool, int],
        actor_training_metrics: Optional[list[dict]],
        total_train_toks: float,
        quad_seqlen_sum: float,
        resp_toks: float,
        actor_gpus: int,
        train_s: float,
    ) -> dict[str, float]:
        """Compute M4 training MFU metrics from resolved dims and summed minibatch stats."""
        L, H, I, V, n_h, n_kv, head_dim, is_qwen35, l_full_attn = mfu_dims
        proj_params_per_layer = (
            2 * H * (n_h * head_dim) + 2 * H * (n_kv * head_dim)
            if not is_qwen35
            else 4 * H * H
        )
        n_active = L * (3 * H * I + proj_params_per_layer)
        flops_dense = 6.0 * n_active * total_train_toks
        flops_attn = 12.0 * l_full_attn * (n_h * head_dim) * quad_seqlen_sum
        flops_lm_head = 6.0 * H * V * (resp_toks if resp_toks > 0 else total_train_toks)
        total_train_flops = flops_dense + flops_attn + flops_lm_head
        peak_flops_per_s = actor_gpus * 989e12
        out: dict[str, float] = {}
        if train_s > 0:
            out["m4/train_mfu_total"] = total_train_flops / (peak_flops_per_s * train_s)
        fwd_bwd_s = sum(
            float(m.get("actor/phase/fwd_bwd_s", 0.0) or 0.0)
            for m in (actor_training_metrics or ())
        )
        if fwd_bwd_s > 0:
            out["m4/train_mfu_fwd_bwd"] = total_train_flops / (
                peak_flops_per_s * fwd_bwd_s
            )
        return out

    def _resolve_mfu_model_dims(
        self,
    ) -> Optional[tuple[int, int, int, int, int, int, int, bool, int]]:
        """Resolve and cache model dimensions for M4 MFU telemetry.

        Prefers explicit fields on ``actor.model``, falling back to the
        HuggingFace ``config.json`` (supporting multimodal ``text_config``) at
        ``rollout.model.model_path`` so ``mbridge=True`` runs do not silently
        fall back to 4B defaults.
        """
        cached = getattr(self, "_cached_mfu_model_dims", False)
        if cached is not False:
            return cached
        model_cfg = self.cfg.actor.get("model", None)
        hf_text: dict = {}
        rollout_cfg = self.cfg.get("rollout", None)
        rollout_model = (
            rollout_cfg.get("model", None) if rollout_cfg is not None else None
        )
        model_path = (
            rollout_model.get("model_path", None) if rollout_model is not None else None
        )
        if model_path:
            cfg_path = os.path.join(str(model_path), "config.json")
            try:
                if os.path.isfile(cfg_path):
                    with open(cfg_path, encoding="utf-8") as fh:
                        raw_hf = json.load(fh)
                    if isinstance(raw_hf, dict):
                        text_cfg = raw_hf.get("text_config")
                        hf_text = text_cfg if isinstance(text_cfg, dict) else raw_hf
            except Exception as exc:
                logging.warning(
                    f"Failed reading HF config.json at {cfg_path} for MFU dims: {exc}"
                )
        if model_cfg is None and not hf_text:
            self._cached_mfu_model_dims = None
            return None

        def _pick(actor_key: str, hf_key: str, default: int) -> int:
            val = model_cfg.get(actor_key, None) if model_cfg is not None else None
            if val is not None and int(val) > 0:
                return int(val)
            hf_val = hf_text.get(hf_key, None)
            if hf_val is not None and int(hf_val) > 0:
                return int(hf_val)
            return int(default)

        L = _pick("num_layers", "num_hidden_layers", 32)
        H = _pick("hidden_size", "hidden_size", 2560)
        I = _pick("ffn_hidden_size", "intermediate_size", 4 * H)
        V = _pick("padded_vocab_size", "vocab_size", 0)
        n_h = _pick("num_attention_heads", "num_attention_heads", 16)
        n_kv = _pick("num_query_groups", "num_key_value_heads", n_h)
        head_dim = _pick("head_dim", "head_dim", H // max(n_h, 1))
        actor_mt = str(model_cfg.get("model_type", "")) if model_cfg is not None else ""
        hf_mt = str(hf_text.get("model_type", ""))
        is_qwen35 = actor_mt == "qwen3_5" or hf_mt.startswith("qwen3_5")
        layer_types = hf_text.get("layer_types")
        if isinstance(layer_types, list) and len(layer_types) == L:
            l_full_attn = sum(1 for lt in layer_types if lt == "full_attention")
        elif is_qwen35:
            interval = int(hf_text.get("full_attention_interval", 4) or 4)
            l_full_attn = L // max(interval, 1)
        else:
            l_full_attn = L
        dims = (L, H, I, V, n_h, n_kv, head_dim, is_qwen35, l_full_attn)
        self._cached_mfu_model_dims = dims
        return dims

    def _on_step_logged(
        self,
        *,
        time_metrics: dict,
        agent_metrics: dict,
        rollout_metrics: dict,
        actor_training_metrics: list[dict],
    ) -> None:
        """Optional hook for subclasses to emit concise step logs or audits."""

    def _push_loaded_versions_to_session_servers(self):
        """Send the loaded versions to every session server.

        The session server records the minimum as the conservative
        `version_start` lower bound of the generates it forwards.
        """
        for server in self._session_servers or []:
            server.set_loaded_versions(self._rollout_loaded_versions).wait()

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

    def _stop_rollouts(self, *, best_effort: bool = False):
        """Stop the session servers, router, and rollout engines idempotently.

        The session servers stop before the router: once serving has ended no
        request can be in flight through the router. On normal exit
        (``best_effort=False``), errors surface directly; on failure teardown
        (``best_effort=True``), each component is stopped independently so one
        broken worker does not leak the remaining servers or router.
        """
        if self._rollouts_stopped:
            return
        self._rollouts_stopped = True

        def _run(label: str, fn) -> None:
            if not best_effort:
                fn()
                return
            try:
                fn()
            except Exception as exc:
                logging.error(f"Best-effort teardown failed for {label}: {exc}")

        if self._session_servers is not None:
            for idx, server in enumerate(self._session_servers):
                _run(f"session_server[{idx}].stop", lambda s=server: s.stop().wait())
            for idx, serve_handle in enumerate(self._session_serve_handles):
                _run(f"session_serve[{idx}].wait", lambda h=serve_handle: h.wait())
            if self._session_router is not None:
                _run("session_router.stop", lambda: self._session_router.stop().wait())
        _run("rollout.stop", super()._stop_rollouts)
