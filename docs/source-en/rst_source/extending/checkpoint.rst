Model Checkpoints
=================

An FSDP worker training one model can use the default checkpoint. To save a separate critic, a data cursor, or a replay buffer, declare that state on the training worker. Synchronous and asynchronous saves use the same declaration. For configuration and recovery, see :doc:`../guides/resume`.

Choose an Extension Point
-------------------------

Override only the hooks you need on ``FSDPModelManager``.

.. list-table::
   :header-rows: 1
   :widths: 29 34 37

   * - State
     - Save hook
     - Restore
   * - Primary model, optimizer, learning rate scheduler
     - Use the default implementation.
     - The framework restores training state and EMA if enabled.
   * - Multiple models or optimizers
     - ``get_checkpoint_components()``
     - The framework loads the same list of components.
   * - Counters, data cursors, or other state
     - ``get_checkpoint_state(step)``
     - Read the files in ``load_checkpoint_state(load_path)``.
   * - Assets with a custom format, such as replay buffers
     - Write synchronously in ``save_checkpoint_assets(save_path)``.
     - Use the same restore hook as for extra state.

How a Save Completes
--------------------

The runner waits for every worker before making a step available for resume.

1. The runner calls ``CheckpointManager.prepare_save()`` to finish the previous save and create an ``.in_progress`` marker in the step directory.
2. Each worker calls ``save_checkpoint()``. A return value of ``True`` means writes are pending. The runner tracks those workers with ``wait_for_save()`` and registers the completion action with ``register_save()``.
3. The runner polls during training. Once every rank succeeds, it publishes any deferred data files, removes the marker, and prunes older checkpoints. A synchronous save can complete at registration.
4. On normal shutdown, the runner waits for outstanding writes and releases resources. If training or a write fails, it closes the queues and leaves the incomplete marker in place. A failed save cannot evict the last recoverable checkpoint.

Each backend protects its snapshot from subsequent training updates. Both implement ``CheckpointTask``. Use ``poll()`` to check progress, ``wait()`` to wait for writes, and ``close()`` to wait and release resources. If a background write fails, subsequent waits raise the error again.

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - Backend
     - Snapshot isolation
     - Background writes
   * - FSDP
     - ``CheckpointWriter`` keys CPU buffers by relative path. The same writer captures live and EMA weights, taking the EMA snapshot before restoring live parameters.
     - One thread per worker runs writes in order. Distributed checkpointing (DCP) uses a separate Gloo process group.
   * - Megatron
     - Megatron reuses synchronized CPU offload buffers and waits before overwriting them.
     - Megatron's native queue saves distributed training state. A custom worker that delegates to its parent must pass the parent's return value back to the runner.

Add State to an FSDP Worker
---------------------------

Implementation Example
~~~~~~~~~~~~~~~~~~~~~~

Suppose your actor already builds a primary model and a separate critic. The critic has its own optimizer and no scheduler. Each rank tracks the next sample with a scalar CPU tensor. Save the following mixin as ``policy_state.py``.

.. code-block:: python

   from pathlib import Path

   import torch
   from rlinf.hybrid_engines.fsdp.strategy.checkpoint import ModelCheckpoint


   class PolicyState:
       def get_checkpoint_components(self) -> list[ModelCheckpoint]:
           return [
               ModelCheckpoint(".", self.model, self.optimizer, self.lr_scheduler),
               ModelCheckpoint(
                   "critic", self.critic, self.critic_optimizer, [],
                   export_full_weights=False,
               ),
           ]

       def get_checkpoint_state(self, step: int) -> dict[str, dict]:
           return {f"cursor_{self._rank}.pt": {"step": step, "cursor": self.cursor}}

       def load_checkpoint_state(self, load_path: str) -> None:
           path = Path(load_path) / f"cursor_{self._rank}.pt"
           state = torch.load(path, map_location="cpu", weights_only=True)
           self.cursor.copy_(state["cursor"])

Put the mixin before ``EmbodiedFSDPActor`` in your training worker's base classes. You can also put the three methods directly on the worker. Enable async saving as in :doc:`../guides/resume` and launch your usual training job.

Each ``ModelCheckpoint`` groups a path, model, optimizers, and schedulers. Pass an empty list for an absent optimizer or scheduler. The default format is ``dcp``. Set ``checkpoint_format="local_shard"`` for rank-local files with the same topology on resume. The critic still gets training shards with ``export_full_weights=False``.

Call Flow
~~~~~~~~~

1. Return all components in the same order on every rank. Paths must be unique, relative to the worker directory, and stable across steps. The root ``.`` uses the manager's offload policy and EMA settings. An override replaces the entire component list. To keep the default model and add another, append to ``super().get_checkpoint_components()``.
2. The framework saves each component, then snapshots extra state. Each rank writes its own cursor. For a shared file, only one rank returns the entry. All ranks still participate in any collective used to gather the values.
3. The framework calls the asset hook. Finish writing custom files before returning and let write errors propagate.
4. On resume, the framework restores all components and the primary model's EMA before calling the extra state hook. The example requires the cursor file. To support older checkpoints, decide how to initialize the cursor if that file is missing.

Include every optimizer in its model's ``ModelCheckpoint``. The next forward and backward passes can run during an async save. If the writer is still reading an optimizer's CPU tensors, RLinf waits for the write to finish before ``optimizer.step()`` updates them.

.. warning::

   Before modifying optimizer state in place outside ``step()``, call ``self.finalize_async_checkpoint(blocking=True)``.

For multiple optimizers, see ``rlinf/workers/actor/fsdp_sac_policy_worker.py``. For separate network directories, see ``rlinf/workers/actor/fsdp_iql_policy_worker.py``.

Verify Cursor Recovery on CPU
------------------------------

With RLinf installed, run this command in the directory containing ``policy_state.py``. It calls the writer directly to check the async snapshot and restore hooks in isolation.

.. code-block:: bash

   python - <<'PY'
   from pathlib import Path
   from tempfile import TemporaryDirectory

   import torch
   from policy_state import PolicyState
   from rlinf.hybrid_engines.fsdp.strategy.checkpoint import (
       CheckpointWriter, FSDPCheckpointTask,
   )

   worker = PolicyState()
   worker._rank = 0
   worker.cursor = torch.tensor(17)
   with TemporaryDirectory() as root:
       task = FSDPCheckpointTask(pin_memory=False, thread_count=1)
       task.start()
       try:
           writer = CheckpointWriter(root, task)
           for name, state in worker.get_checkpoint_state(50).items():
               writer.write_extra(state, str(Path(root) / name))
           worker.cursor.zero_()
       finally:
           task.close()
       worker.load_checkpoint_state(root)
       assert worker.cursor.item() == 17
       print(worker.cursor.item())
   PY

The command should print ``17``. In a training run, save and resume once to verify both models' optimizer step counts and the next sample on each rank.
