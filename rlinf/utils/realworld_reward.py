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

"""A driver-owned real-world reward service and a light client for robot nodes.

The reward worker imports training code (FSDP, transformers). Robot control
nodes usually lack those packages, so they must never import the worker. The
driver launches the worker plus a small named RPC actor, and only that actor's
name crosses into the robot environment.
"""

from typing import Any, Optional

from omegaconf import OmegaConf, open_dict


class RealWorldRewardService:
    """Forward reward requests to a colocated reward worker.

    Ray imports an actor's class wherever a named handle is resolved, so this
    class stays free of training imports; only the GPU-side instance holds the
    heavy worker handle.

    Args:
        worker_name: Ray actor name of the reward worker.
    """

    def __init__(self, worker_name: str):
        import ray

        from rlinf.scheduler import Cluster

        self._worker = ray.get_actor(worker_name, namespace=Cluster.NAMESPACE)

    def ready(self) -> bool:
        """Confirm the reward worker handle was resolved."""
        return True

    def compute_reward(self, observations: dict[str, Any]) -> Any:
        """Score observations with the reward worker."""
        import ray

        return ray.get(self._worker.compute_reward.remote(observations))


class _Done:
    """A finished call, shaped like a worker-group result for ``FrankaEnv``."""

    def __init__(self, value: Any):
        self._value = value

    def wait(self) -> list[Any]:
        return [self._value]


class RealWorldRewardClient:
    """Call a running ``RealWorldRewardService`` by name.

    Mirrors the worker-group calls ``FrankaEnv`` makes (``compute_reward(...)
    .wait()`` and ``_close()``). The driver owns the service, so closing the
    client leaves it running.

    Args:
        service_name: Ray actor name of the service in the RLinf namespace.
    """

    def __init__(self, service_name: str):
        import ray

        from rlinf.scheduler import Cluster

        self._actor = ray.get_actor(service_name, namespace=Cluster.NAMESPACE)

    def compute_reward(self, observations: dict[str, Any]) -> _Done:
        """Score observations on the reward node, blocking until done."""
        import ray

        return _Done(ray.get(self._actor.compute_reward.remote(observations)))

    def _close(self) -> None:
        """Drop the handle; the driver closes the service."""
        self._actor = None


class RealWorldRewardOwner:
    """Own the reward worker group and its service actor on the driver."""

    def __init__(self, group: Any, service: Any, service_name: str):
        self._group = group
        self._service = service
        self.service_name = service_name

    def close(self) -> None:
        """Kill the service actor, then close the worker group; safe to repeat."""
        import ray

        service, self._service = self._service, None
        group, self._group = self._group, None
        try:
            if service is not None:
                ray.kill(service, no_restart=True)
        finally:
            if group is not None:
                group._close()


def launch_realworld_reward_service(override_cfg: Any) -> RealWorldRewardOwner:
    """Start the reward worker and its named service at the configured placement.

    Call on a driver that has the reward worker's training dependencies. Pass
    only ``owner.service_name`` to robot environments, and call
    ``owner.close()`` once they are done.

    Args:
        override_cfg: Env ``override_cfg`` carrying ``reward_worker_cfg`` and
            the ``reward_worker_*`` placement keys.

    Returns:
        The owner of the worker group and service.
    """
    import ray
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    from rlinf.scheduler import Cluster, WorkerAddress
    from rlinf.workers.reward.reward_worker import EmbodiedRewardWorker

    reward_cfg = override_cfg["reward_worker_cfg"]
    if not isinstance(reward_cfg, dict):
        reward_cfg = OmegaConf.to_container(reward_cfg, resolve=True)
    node_rank = override_cfg["reward_worker_node_rank"]
    node_group_label: Optional[str] = override_cfg.get("reward_worker_node_group")

    group = EmbodiedRewardWorker.launch_for_realworld(
        reward_cfg=reward_cfg,
        node_rank=node_rank,
        node_group_label=node_group_label,
        hardware_rank=override_cfg.get("reward_worker_hardware_rank"),
    )
    service = None
    try:
        group.init_worker().wait()
        worker_name = WorkerAddress(
            root_group_name=group.worker_group_name, ranks=0
        ).get_name()
        cluster = Cluster()
        node = cluster.get_node_info(node_rank)
        node_group = cluster.get_node_group(node_group_label)
        python_interpreter = (
            node_group.get_node_python_interpreter_path(node_rank)
            if node_group is not None
            else None
        ) or node.python_interpreter_path
        service_name = f"{worker_name}-service"
        service = (
            ray.remote(RealWorldRewardService)
            .options(
                name=service_name,
                namespace=Cluster.NAMESPACE,
                num_cpus=0,
                runtime_env={"py_executable": python_interpreter},
                scheduling_strategy=NodeAffinitySchedulingStrategy(
                    node.ray_id, soft=False
                ),
            )
            .remote(worker_name)
        )
        ray.get(service.ready.remote())
    except BaseException:
        try:
            if service is not None:
                ray.kill(service, no_restart=True)
        finally:
            group._close()
        raise
    return RealWorldRewardOwner(group, service, service_name)


def launch_reward_service_for_cfg(
    cfg: Any, component_placement: Any, cluster: Any
) -> Optional[RealWorldRewardOwner]:
    """Launch the service for a training config and record its name.

    Does nothing unless ``reward.use_reward_model`` and
    ``reward.standalone_realworld`` are set. Otherwise it starts the reward
    worker at the ``reward`` placement and writes the service name to
    ``cfg.reward.service_name``, which env workers hand to real-world envs.

    Args:
        cfg: The full run config (Hydra struct configs are fine).
        component_placement: Placement holding the ``reward`` component.
        cluster: The RLinf cluster.

    Returns:
        The service owner to close after training, or ``None``.
    """
    reward = cfg.get("reward", {})
    if not (
        reward.get("use_reward_model", False)
        and reward.get("standalone_realworld", False)
    ):
        return None
    placement = component_placement.get_strategy("reward").get_placement(cluster)[0]
    owner = launch_realworld_reward_service(
        {
            "reward_worker_cfg": OmegaConf.to_container(reward, resolve=True),
            "reward_worker_node_rank": placement.cluster_node_rank,
            "reward_worker_node_group": placement.node_group_label,
            "reward_worker_hardware_rank": component_placement.get_hardware_ranks(
                "reward"
            )[0],
        }
    )
    try:
        with open_dict(cfg.reward):
            cfg.reward.service_name = owner.service_name
    except BaseException:
        owner.close()
        raise
    return owner
