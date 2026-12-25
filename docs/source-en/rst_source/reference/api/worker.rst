Worker Interface
===================================

This section provides a detailed introduction to the unified interface design of Worker and WorkerGroup in RLinf.  
The **Worker** is the fundamental unit of execution in RLinf. Different stages of RL training will inherit from it in order to achieve unified communication and scheduling.  
The **WorkerGroup** is a collection of multiple Workers, allowing users to avoid dealing with the complexities of distributed training directly.  
With WorkerGroup, users can more easily manage and schedule multiple Workers, enabling more efficient distributed training.

Worker
-------

.. autoclass:: rlinf.scheduler.Worker
   :members: worker_address, create_group, send, recv, send_tensor, recv_tensor,
      create_channel, connect_channel, broadcast, create_http_server,
      close_http_server, connect_http_server, close_http_client, close_all_http
   :member-order: bysource
   :class-doc-from: class
   :exclude-members: __new__

.. autoattribute:: rlinf.scheduler.Worker.is_restarted

.. autoattribute:: rlinf.scheduler.Worker.restart_count

.. autoattribute:: rlinf.scheduler.Worker.restart_info

.. automethod:: rlinf.scheduler.Worker.on_restart

.. autoclass:: rlinf.scheduler.WorkerRestartInfo

.. autoclass:: rlinf.scheduler.PendingCall

WorkerGroup
-----------

.. autoclass:: rlinf.scheduler.worker.WorkerGroup
   :members:
   :member-order: bysource

.. autoclass:: rlinf.scheduler.ErrorPolicy
   :members:

.. autoexception:: rlinf.scheduler.WorkerGroupFuncExecutionError
   :members:
