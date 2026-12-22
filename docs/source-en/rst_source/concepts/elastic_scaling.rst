Elastic Scaling and Fault Tolerance
===================================

RLinf lets a distributed RL job grow onto added GPUs or nodes, shrink to release idle hardware, and recover from worker or channel crashes without restarting the entire run. This page explains the slot-and-instance model behind both, how scaling and recovery share one lifecycle, how communication reconnects, and what the scheduler leaves to the runner.

Separating Slots from Instances
-------------------------------

In a static distributed job, a worker's identity is tied to one OS process on one GPU: if that process crashes or exits, every peer holding a communicator or handle to it breaks, and the whole job has to restart from a checkpoint. Long-running RL jobs do not fit that model because cluster size changes over time and individual inference, environment, or tool workers fail far more often than the whole cluster.

RLinf decouples the two by splitting each worker into a persistent logical **slot** and an ephemeral physical **instance**.

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - Dimension
     - Slot (logical)
     - Instance (physical)
   * - Identity
     - Group name and rank address (for example, rank 1 in a rollout group).
     - One Ray actor process bound to a specific node and GPU, with a fresh unique ID on every launch.
   * - Lifetime
     - Survives crashes and can be reused after scale-down.
     - Temporary; ends on crash, node loss, or scale-down.
   * - Holds
     - Logical position in the group and peer addressing relationships.
     - Process memory, GPU allocation, and active network sockets.

Because peers address slots, losing or replacing an instance leaves the rest of the topology intact. Scaling up, scaling down, and recovering from a crash all reduce to one primitive: binding, unbinding, or replacing physical instances behind logical slots.

One Lifecycle for Scaling and Recovery
--------------------------------------

Once slots and instances are separate, runtime membership changes and failure recovery follow the same four transitions.

.. list-table::
   :header-rows: 1
   :widths: 24 38 38

   * - Event
     - Effect on slot and instance
     - Effect on surviving peers
   * - Dynamic node join and scale-up
     - The cluster registers joined nodes automatically; scale-up binds fresh instances to freed slots first (lowest rank first), then allocates additional slots.
     - Keep running; you can initialize added slots before routing traffic to them.
   * - Scale-down
     - Unbinds and terminates the target slot's instance (gracefully or immediately) and returns the rank to the free pool.
     - Surviving ranks continue, and stale links to the removed slot invalidate automatically.
   * - Automatic restart and retry
     - Replaces the crashed instance in the same slot with a fresh instance ID and replays only the failed call on that rank.
     - Healthy ranks keep their results and never restart.
   * - Non-fatal failure isolation
     - With fail-fast off, the scheduler prunes dead instances and returns ``None`` for failed slots when auto-restart is off, or raises an execution error once restart budgets are exhausted.
     - Surviving ranks stay alive so the runner can continue with reduced capacity or scale up replacements later.

The snippet below shows how the same logical slot (rank 1) moves across physical instances during a run while rank 0 stays untouched:

.. code-block:: python

   # Initial run: slot 0 -> GPU 0, slot 1 -> GPU 1
   workers = RolloutWorker.create_group().launch(
       cluster=cluster,
       placement_strategy=FlexiblePlacementStrategy([[0], [1]]),
   )

   # Unbind slot 1 and free GPU 1; slot 0 continues uninterrupted.
   workers.scale_down([1])

   # Rebind slot 1 to a fresh instance on GPU 4 (for example, on a joined node).
   workers.scale_up(FlexiblePlacementStrategy([[4]]))

Rank 0 never restarts or re-initializes. To the rest of the job, slot 1 left and came back on another GPU.

Slot-Addressed Communication Recovery
-------------------------------------

Replacing an instance behind a slot only works if communication between slots survives the swap. If a surviving peer kept using an old process group or stale socket, the next transfer to that slot would hang or fail.

RLinf handles instance swaps across both transport layers:

- **Point-to-point connections**: Connections record the unique instance ID of each participating slot and version each rendezvous with a monotonic epoch. When a slot's instance dies, restarts, or is scaled down and later reused, RLinf notifies connected peers, aborts blocked transfers, invalidates the old connection metadata, and builds a fresh communicator on the next transfer.
- **Asynchronous channels**: Channel queues route by logical name. If a producer or consumer worker crashes or scales, healthy peers on the same channel keep running. When created with ``auto_recovery=True`` (default ``False`` so channel crashes fail fast), the channel owner also monitors its channel actors, recreates any crashed actor, and reconnects producers and consumers.

Scheduler vs. Runner Responsibilities
-------------------------------------

The scheduler owns process lifecycles and transport recovery; the runner owns model weights, request routing, and training semantics.

- **The scheduler handles**: discovering joined Ray nodes, managing slot-to-instance bindings and GPU allocations, restarting failed ranks within retry budgets, and rebuilding broken collectives and channels.
- **The runner controls**: draining in-flight requests before scaling down a serving instance, loading weights onto added instances before routing traffic to them, updating weight-sync target lists, and deciding how interrupted trajectories fit the training algorithm's staleness or on-policy rules.

Next Steps
----------

- :doc:`../guides/elastic_scaling`: hands-on examples for scaling worker groups, adding nodes mid-run, and configuring fault tolerance.
- :doc:`worker`: worker addressing, group calls, and execution handles.
- :doc:`collective`: point-to-point connection and broadcast communication semantics.
- :doc:`channel`: queue-based communication between worker groups.
- :doc:`../reference/api/worker`: complete Python API reference for worker groups and scaling methods.
