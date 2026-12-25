Worker and WorkerGroup
======================

``Worker`` and ``WorkerGroup`` are RLinf's core execution abstractions. Every RL role—actor, rollout, environment, reward, critic, or agent—subclasses ``Worker`` so it can be placed onto any node or accelerator and orchestrated uniformly as a group. For full API signatures, see :doc:`../reference/api/worker`.

Worker
------

A ``Worker`` represents a single remote process or execution unit. By inheriting from ``Worker``, a component gains:

- Remote execution on any node and accelerator assigned by ``Cluster``.
- Peer-to-peer and collective communication with other workers across groups.
- Automatic distributed environment setup (``MASTER_ADDR``, ``MASTER_PORT``, ``RANK``, ``LOCAL_RANK``, and ``WORLD_SIZE``).

WorkerTimer
~~~~~~~~~~~

RLinf includes a built-in timer to profile worker methods without external instrumentation.

**Context manager usage**:

.. code-block:: python

   class MyWorker(Worker):
       def run_training(self, batch):
           with self.worker_timer("run_training"):
               return self.train_step(batch)

       def train_step(self, batch): ...

**Decorator usage**:

.. code-block:: python

   class MyWorker(Worker):
       @Worker.timer("run_training")
       def run_training(self, batch):
           return self.train_step(batch)

       @Worker.timer("train_step")
       def train_step(self, batch): ...

**Retrieving timing metrics**:

.. code-block:: python

   handle = worker_group.run_training(...)
   result = handle.wait()
   timing = handle.consume_durations()  # dict of tag -> duration

Timer tags are aggregated across ranks in the worker group (reducing with ``max`` by default), and both outer and nested tags appear in the returned dictionary.

WorkerInfo
~~~~~~~~~~

``WorkerInfo`` captures runtime metadata for a worker so peers can exchange placement details without extra remote lookups:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Attribute
     - Description
   * - ``address``
     - Hierarchical ``WorkerAddress`` of the worker.
   * - ``rank``
     - Rank of the worker within its group.
   * - ``cluster_node_rank``
     - Node rank hosting the worker.
   * - ``accelerator_rank``
     - Accelerator ID assigned to the worker.
   * - ``node_ip``
     - IP address of the hosting node.
   * - ``available_accelerators``
     - List of global accelerator device IDs visible to the worker.

WorkerAddress
~~~~~~~~~~~~~

``WorkerAddress`` gives every worker a hierarchical name made of its root group name and rank path—for example, ``"ActorGroup:0"`` and ``"ActorGroup:1"``, or ``"ActorGroup:0:0"`` when a worker spawns child sub-workers. Helpers such as ``get_name()``, ``get_parent_rank()``, ``get_parent_address()``, and ``get_child_address(rank)`` let any worker address peers across groups.

Communication Methods
~~~~~~~~~~~~~~~~~~~~~

A ``Worker`` exposes three communication patterns:

- **Point-to-point messaging**: ``send(object, dst_group_name, dst_rank, async_op=False)`` and ``recv(src_group_name, src_rank, async_op=False)`` transfer arbitrary Python objects or mixed CPU and GPU tensors, while direct tensor send/receive methods transfer pre-allocated tensors without extra metadata overhead. Actual transport is delegated to ``Connection`` (see :ref:`collectivegroup_p2p`).
- **Worker HTTP services**: ``create_http_server(name, register=False)`` (set ``register=True`` to publish the URL in the cluster connection manager), ``connect_http_server(url_or_name)``, and the matching close helpers expose and connect to HTTP endpoints backed by the same scheduler connection layer (see :doc:`http_transport`).
- **Channels**: ``create_channel(name, node_id=0, maxsize=0)`` and ``connect_channel(name)`` connect workers to FIFO queues for producer-consumer data flow using ``put()``, ``get()``, and ``get_batch()`` (see :doc:`channel`).

WorkerGroup
-----------

``WorkerGroup`` launches and manages a collection of workers of the same class:

- **Group Creation**: ``MyWorker.create_group(...).launch(cluster, placement_strategy=placement)`` resolves how many workers to spawn and where each runs (see :doc:`placement`), injects distributed environment variables, and delegates actor creation to ``Cluster``.
- **Collective Method Calls**: Calling a worker method on the group invokes it in parallel across all ranks. Call ``.wait()`` on the returned handle to gather results. Use ``execute_on(ranks)`` when only a subset of ranks should run the next call.

Restoring a worker before replay
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A replacement worker may need to reload a model before it can retry a call.
Set both ``max_restarts`` and ``max_func_retries`` to nonzero values in
``launch()`` to enable automatic recovery. The constructor can check
:attr:`self.is_restarted <rlinf.scheduler.Worker.is_restarted>` and :attr:`self.restart_count <rlinf.scheduler.Worker.restart_count>` to distinguish a restart
from a cold start. A partial restart keeps the surviving group's master
address when the lowest rank stays online.

Override ``on_restart(info)`` to restore local state after registration and
before replay. The hook can be synchronous or asynchronous. It receives a
:class:`~rlinf.scheduler.WorkerRestartInfo` with the rank's placement, previous worker ID and
pending calls. For example, check ``info.pending_calls`` to see whether
initialization will run again. The context remains available through
:attr:`self.restart_info <rlinf.scheduler.Worker.restart_info>`. A failed hook consumes one restart attempt. Other
ranks may still be busy, so keep collective operations out of the hook.

If a distributed process group must restart together, pass
``restart_group_on_failure=True`` to ``launch()`` with automatic recovery
enabled. All current ranks restart, including idle peers. A failed constructor
or hook rolls back the whole attempt. Calls keep results already collected
and replay only unfinished ranks after every hook succeeds.

With automatic recovery enabled, pass ``standby=True`` to ``launch()`` to
preload a replacement Python process per rank. Each spare costs extra host
memory. Define ``standby_initializers`` as a tuple of ``"module:callable"``
hooks and override :meth:`~rlinf.scheduler.Worker.standby_environment` to supply import settings.
Hooks must leave Ray and distributed process groups uninitialized.
Recovery starts a fresh interpreter if the spare is unavailable or its
environment differs. A successful restart prepares a new spare.

Stopping Workers
~~~~~~~~~~~~~~~~

Call ``group.shutdown()`` to stop the group. It waits for the shutdown hooks
to finish or time out. To interrupt work on selected ranks, call
``group.scale_down(ranks, force=True)`` to skip those hooks.

The scheduler unregisters the selected workers as a batch before notifying
surviving peers. It checks the instance ID and slot generation so a late
request cannot unregister a replacement at the same rank.

Next Steps
----------

- :doc:`../reference/api/worker`: full ``Worker`` and ``WorkerGroup`` API reference.
- :doc:`placement`: placement strategies mapping worker groups to hardware.
- :doc:`elastic_scaling`: slot-and-instance model for runtime scaling and fault tolerance.
- :doc:`channel`: queue-based communication between worker groups.
