Elastic Scaling and Fault Tolerance
===================================

Scale worker groups up or down during a run, add machines to a live cluster, and recover from worker or channel crashes without restarting the whole job. Use these controls when cluster capacity changes mid-run or a single worker failure should not abort training.

Prerequisites
-------------

Before scaling across GPUs or nodes, make sure you have:

- A working Ray cluster configured as in :doc:`multi_node` (single-node runs start Ray automatically).
- Idle GPUs on existing nodes, or additional machines ready to join the same Ray head node.
- Familiarity with placement strategies in :doc:`../concepts/placement`.

Scale a Worker Group
--------------------

Launch a worker group on your initial GPUs, then pass a placement strategy to add ranks or a rank list to remove them.

The example below starts a two-worker group on GPUs 0 and 1, scales up onto GPU 2, initializes only the added rank, scales rank 1 down, and scales back up to reuse rank 1:

.. code-block:: python

   from rlinf.scheduler import Cluster, FlexiblePlacementStrategy, Worker


   class RolloutWorker(Worker):
       def setup(self):
           return f"ready on rank {self._rank}"

       def step(self, batch):
           return (self._rank, batch)


   cluster = Cluster(num_nodes=1)
   workers = RolloutWorker.create_group().launch(
       cluster=cluster,
       placement_strategy=FlexiblePlacementStrategy([[0], [1]]),
   )
   workers.setup().wait()

   # Add a worker on GPU 2 (returns the assigned rank list [2]) and initialize only that rank.
   new_ranks = workers.scale_up(FlexiblePlacementStrategy([[2]]))
   workers.execute_on(*new_ranks).setup().wait()

   # Remove rank 1 gracefully and release GPU 1.
   workers.scale_down([1])

   # Reuses the lowest freed rank (returns [1]).
   reused_ranks = workers.scale_up(FlexiblePlacementStrategy([[1]]))
   workers.execute_on(*reused_ranks).setup().wait()

Choose between graceful and forced removal when scaling down:

- **Graceful scale-down** (default, ``force=False``): shuts down the removed ranks cleanly, updates active membership on surviving ranks, and releases their GPUs.
- **Forced scale-down** (``force=True``): terminates the removed actors immediately without waiting for an in-flight call to finish. Use this when long-running tasks occupy other ranks or the target ranks cannot exit on their own.

The next scale-up reuses the lowest freed rank first, and point-to-point collectives or channels talking to that rank reconnect on the next transfer.

Add Nodes During Training
-------------------------

You can add machines mid-run without setting ``cluster.num_nodes`` to the peak size up front.

On each joining machine, activate the same Python environment used on the head node, export a unique ``RLINF_NODE_RANK``, and join the head Ray address:

.. code-block:: bash

   export RLINF_NODE_RANK=1
   ray start --address='<head_ip>:6379'

Here ``<head_ip>`` is the head node IP reachable from the worker node (replace ``6379`` if you started the head on another port).

The cluster registers the joined node's GPUs in the background. Once ``ray start`` succeeds, pass that node's global hardware ranks directly when scaling up.

.. warning::

   Ray freezes environment variables when ``ray start`` runs. Export ``RLINF_NODE_RANK`` and any network variables before starting Ray on every node.

   On multi-node clusters whose RDMA/RoCE interfaces live on separate rail-isolated subnets, peer-to-peer transfers across different GPU indices can time out over RDMA. Export ``RLINF_COMM_NET_DEVICES=eth0``, ``NCCL_IB_DISABLE=1``, and ``NCCL_SOCKET_IFNAME=eth0`` (substituting your reachable Ethernet interface) on both the head node and joining nodes before ``ray start``.

Configure Fault Tolerance
-------------------------

Configure two independent behaviors: whether a crashed rank restarts automatically, and whether an unrecoverable failure stops the driver.

Enable Automatic Restart and Retry
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Set both ``max_restarts`` and ``max_func_retries`` to non-zero values (or ``-1`` for unlimited attempts) when launching a worker group:

.. code-block:: python

   workers = RolloutWorker.create_group().launch(
       cluster=cluster,
       placement_strategy=FlexiblePlacementStrategy([[0], [1]]),
       max_restarts=3,
       max_func_retries=3,
   )

When a worker crashes during a remote call, RLinf restarts that rank, resets its point-to-point collectives and channels, and replays the failed call. Healthy ranks keep their results.

To also recreate crashed channel actors automatically (off by default so channel failures propagate immediately), pass ``auto_recovery=True`` when creating the channel:

.. code-block:: python

   from rlinf.scheduler import Channel

   rollout_channel = Channel.create("Rollout", auto_recovery=True)

Continue After an Unrecoverable Failure
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

By default (``failover=True``), an unrecoverable worker failure exits the driver. To keep surviving ranks running and handle the failure in your runner, set ``failover=False`` at launch or call ``workers.set_failover_mode(False)`` at runtime:

- **With auto-restart disabled** (default ``max_restarts=0`` and ``max_func_retries=0``): failed ranks are removed from active membership automatically, and ``.wait()`` returns partial results with ``None`` at failed rank positions.
- **With auto-restart enabled**: once a rank exhausts ``max_restarts`` or ``max_func_retries``, ``.wait()`` raises an execution error without terminating the driver.

.. code-block:: python

   from rlinf.scheduler import WorkerGroupFuncExecutionError

   workers = RolloutWorker.create_group().launch(
       cluster=cluster,
       placement_strategy=FlexiblePlacementStrategy([[0], [1]]),
       max_restarts=1,
       max_func_retries=1,
       failover=False,
   )
   # You can also switch this behavior at runtime:
   # workers.set_failover_mode(False)

   try:
       results = workers.step(batch).wait()
   except WorkerGroupFuncExecutionError:
       # Sync dead ranks and continue using surviving ranks, or scale up replacements.
       dead_ranks = workers.sync_worker_state()

To handle an error on a single remote call without changing group-wide failover settings—or without pruning a healthy worker such as a router or buffer service—set a per-call error policy:

- **Raise without pruning** (``on_error=ErrorPolicy.RAISE``): bypasses the group's ``max_restarts`` / ``max_func_retries`` budgets and raises an execution error from ``.wait()`` on the first failure without terminating the driver or pruning the failing worker.
- **Prune failed ranks** (``on_error=ErrorPolicy.PRUNE``): bypasses the group's ``max_restarts`` / ``max_func_retries`` budgets, prunes failed ranks on the first failure, and returns ``None`` in their slots without raising.
- **Fail fast** (``on_error=ErrorPolicy.FAILOVER``): runs the group's auto-recovery budgets first, then exits the driver on unrecoverable failure for that call.

.. code-block:: python

   from rlinf.scheduler import ErrorPolicy, WorkerGroupFuncExecutionError

   # Scale up a candidate rank and surface any setup error without killing or pruning it.
   new_ranks = workers.scale_up(FlexiblePlacementStrategy([[2]]))
   try:
       workers.execute_on(*new_ranks, on_error=ErrorPolicy.RAISE).setup().wait()
   except WorkerGroupFuncExecutionError:
       workers.scale_down(new_ranks, force=True)

   # Apply to all active ranks of a group (for example, a singleton router or buffer worker).
   try:
       workers.on_error(ErrorPolicy.RAISE).step(batch).wait()
   except WorkerGroupFuncExecutionError:
       pass

Next Steps
----------

- :doc:`../concepts/elastic_scaling`: the slot-and-instance model behind runtime scaling and communication recovery.
- :doc:`../reference/api/worker`: full worker-group API reference, including scaling and failover parameters.
