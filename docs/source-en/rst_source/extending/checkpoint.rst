Checkpoint Design and Integration
=================================

A checkpoint brings the model, optimizer, and data cursor back to the same training step. In PPO, the runner coordinates the actor and critic if they run in separate worker groups. If one FSDP worker owns both networks, declare both models on that worker. For save intervals, async configuration, and resume commands, see :doc:`../guides/resume`.

Responsibilities by Layer
-------------------------

Choose the extension point based on who owns the state. Synchronous and asynchronous saves use the same interfaces.

.. list-table::
   :header-rows: 1
   :widths: 22 35 43

   * - Layer
     - Interface or Class
     - Responsibility
   * - Training loop
     - Runner save and resume methods
     - Choose the step and directory, order the worker calls, and save task progress.
   * - Across steps
     - ``CheckpointManager``
     - Track pending writes, mark checkpoints ready for resume, and prune older checkpoints.
   * - One save
     - ``CheckpointTransaction``
     - Track the worker groups for one save. Pass the same step and temporary flag to each group.
   * - Training component
     - Actor or critic worker
     - Save and restore the state each rank owns and report progress to the runner.
   * - Training backend
     - ``FSDPModelManager`` and ``MegatronModelManager``
     - Implement worker save and load methods. Protect snapshots from later training updates.
   * - Background writes
     - ``CheckpointTask``
     - Manage a process-local queue and report completion or errors to the worker.

Once the workers queue their snapshots for step 50, training on step 51 can overlap disk writes. This example shows the first poll confirming completion.

.. raw:: html

   <div style="overflow-x:auto;margin:1.25rem 0">
     <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 846" width="100%" role="img" aria-label="Workers queue step 50 snapshots and report pending writes. Step 51 training overlaps disk I/O. The manager publishes step 50 only after all ranks succeed." font-family="Arial, 'PingFang SC', 'Microsoft YaHei', 'Noto Sans CJK SC', sans-serif" style="display:block;min-width:780px">
       <defs>
         <marker id="ckpt-en-call" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 1 L10 5 L0 9Z" fill="#2563eb"/></marker>
         <marker id="ckpt-en-reply" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 1 L10 5 L0 9Z" fill="#0d9488"/></marker>
         <marker id="ckpt-en-queue" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 1 L10 5 L0 9Z" fill="#ea580c"/></marker>
         <marker id="ckpt-en-train" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 1 L10 5 L0 9Z" fill="#7c3aed"/></marker>
       </defs>
       <rect x="2" y="2" width="1116" height="842" rx="17" fill="#fff" stroke="#dbe3ed" stroke-width="1.5"/>
       <text x="26" y="40" text-anchor="start" font-size="23" font-weight="700" fill="#0f172a">Async Checkpoint Timeline</text>
       <path d="M641 34H675" stroke="#2563eb" stroke-width="2.3" marker-end="url(#ckpt-en-call)"/>
       <text x="685" y="39" text-anchor="start" font-size="15" fill="#475569">Call</text>
       <path d="M753 34H787" stroke="#0d9488" stroke-width="2.3" stroke-dasharray="7 5" marker-end="url(#ckpt-en-reply)"/>
       <text x="797" y="39" text-anchor="start" font-size="15" fill="#475569">Return</text>
       <path d="M891 34H925" stroke="#ea580c" stroke-width="2.3" marker-end="url(#ckpt-en-queue)"/>
       <text x="935" y="39" text-anchor="start" font-size="15" fill="#475569">Background I/O</text>
       <!-- Runner, transaction, worker group and per-rank queue -->
       <rect x="118" y="68" width="200" height="64" rx="10" fill="#0f172a" stroke="#0f172a" stroke-width="1.6"/>
       <text x="218" y="94" text-anchor="middle" font-size="18" font-weight="700" fill="#fff">Runner</text>
       <text x="218" y="117" text-anchor="middle" font-size="14.5" fill="#fff">Training loop</text>
       <rect x="338" y="68" width="264" height="64" rx="10" fill="#eff6ff" stroke="#2563eb" stroke-width="1.6"/>
       <text x="470" y="94" text-anchor="middle" font-size="18" font-weight="700" fill="#1e40af">CheckpointManager</text>
       <text x="470" y="117" text-anchor="middle" font-size="14.5" fill="#1e40af">CheckpointTransaction</text>
       <rect x="631" y="68" width="238" height="64" rx="10" fill="#f0fdfa" stroke="#0d9488" stroke-width="1.6"/>
       <text x="750" y="94" text-anchor="middle" font-size="18" font-weight="700" fill="#0f766e">Actor / Critic Worker</text>
       <text x="750" y="117" text-anchor="middle" font-size="14.5" fill="#0f766e">Snapshot on each rank</text>
       <rect x="889" y="68" width="210" height="64" rx="10" fill="#fff7ed" stroke="#ea580c" stroke-width="1.6"/>
       <text x="994" y="94" text-anchor="middle" font-size="18" font-weight="700" fill="#9a3412">CheckpointTask</text>
       <text x="994" y="117" text-anchor="middle" font-size="14.5" fill="#9a3412">Process-local queue</text>
       <rect x="18" y="148" width="1084" height="307" rx="12" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1.25"/>
       <rect x="18" y="148" width="90" height="307" rx="11" fill="#dbeafe" stroke="#bfdbfe" stroke-width="1.25"/>
       <text x="63" y="296.5" text-anchor="middle" font-size="16" font-weight="700" fill="#1e40af">Step 50</text>
       <text x="63" y="320.5" text-anchor="middle" font-size="14" fill="#1e40af">Capture</text>
       <rect x="18" y="464" width="1084" height="150" rx="12" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1.25"/>
       <rect x="18" y="464" width="90" height="150" rx="11" fill="#ede9fe" stroke="#ddd6fe" stroke-width="1.25"/>
       <text x="63" y="534" text-anchor="middle" font-size="16" font-weight="700" fill="#5b21b6">Step 51</text>
       <text x="63" y="558" text-anchor="middle" font-size="14" fill="#5b21b6">Overlap</text>
       <rect x="18" y="624" width="1084" height="200" rx="12" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1.25"/>
       <rect x="18" y="624" width="90" height="200" rx="11" fill="#ccfbf1" stroke="#99f6e4" stroke-width="1.25"/>
       <text x="63" y="719" text-anchor="middle" font-size="16" font-weight="700" fill="#0f766e">Step 50</text>
       <text x="63" y="743" text-anchor="middle" font-size="14" fill="#0f766e">Commit</text>
       <path d="M218 132V758" stroke="#94a3b8" stroke-width="1.7" stroke-dasharray="6 5"/>
       <path d="M470 132V758" stroke="#93c5fd" stroke-width="1.7" stroke-dasharray="6 5"/>
       <path d="M750 132V758" stroke="#5eead4" stroke-width="1.7" stroke-dasharray="6 5"/>
       <path d="M994 132V758" stroke="#fdba74" stroke-width="1.7" stroke-dasharray="6 5"/>
       <!-- Step 50 -->
       <path d="M218 188H470" stroke="#2563eb" stroke-width="2.3" marker-end="url(#ckpt-en-call)"/>
       <text x="344" y="179" text-anchor="middle" font-size="16" font-weight="700" fill="#1e40af">poll()</text>
       <path d="M218 206H430V232H218" stroke="#2563eb" stroke-width="2.3" marker-end="url(#ckpt-en-call)"/>
       <text x="344" y="223" text-anchor="middle" font-size="16" font-weight="700" fill="#1e40af">_save_checkpoint()</text>
       <path d="M218 276H470" stroke="#2563eb" stroke-width="2.3" marker-end="url(#ckpt-en-call)"/>
       <text x="344" y="267" text-anchor="middle" font-size="16" font-weight="700" fill="#1e40af">begin_save()</text>
       <path d="M218 320H470" stroke="#2563eb" stroke-width="2.3" marker-end="url(#ckpt-en-call)"/>
       <text x="344" y="311" text-anchor="middle" font-size="16" font-weight="700" fill="#1e40af">save_worker()</text>
       <path d="M470 320H750" stroke="#2563eb" stroke-width="2.3" marker-end="url(#ckpt-en-call)"/>
       <text x="610" y="311" text-anchor="middle" font-size="16" font-weight="700" fill="#1e40af">save_checkpoint()</text>
       <rect x="490" y="242" width="287" height="40" rx="8" fill="#eff6ff" stroke="#bfdbfe" stroke-width="1.25"/>
       <text x="633" y="268" text-anchor="middle" font-size="15" font-weight="700" fill="#1e40af">Create .in_progress marker</text>
       <rect x="540" y="160" width="535" height="70" rx="9" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.25"/>
       <text x="562" y="187" text-anchor="start" font-size="16" font-weight="700" fill="#0f766e">FSDP</text>
       <text x="688" y="187" text-anchor="start" font-size="15" fill="#0f172a">Collect declared ModelCheckpoint state</text>
       <text x="562" y="213" text-anchor="start" font-size="16" font-weight="700" fill="#0f766e">Megatron</text>
       <text x="688" y="213" text-anchor="start" font-size="15" fill="#0f172a">Prepare distributed training state</text>
       <path d="M750 356H994" stroke="#ea580c" stroke-width="2.3" marker-end="url(#ckpt-en-queue)"/>
       <text x="872" y="347" text-anchor="middle" font-size="16" font-weight="700" fill="#9a3412">Enqueue snapshot</text>
       <!-- The queue runs while training resumes -->
       <path d="M750 415H470" stroke="#0d9488" stroke-width="2.3" stroke-dasharray="7 5" marker-end="url(#ckpt-en-reply)"/>
       <text x="610" y="406" text-anchor="middle" font-size="16" font-weight="700" fill="#0f766e">True · writes pending</text>
       <path d="M470 442H218" stroke="#0d9488" stroke-width="2.3" stroke-dasharray="7 5" marker-end="url(#ckpt-en-reply)"/>
       <text x="344" y="433" text-anchor="middle" font-size="16" font-weight="700" fill="#0f766e">Exit block, save pending</text>
       <rect x="131" y="476" width="713" height="125" rx="10" fill="#f5f3ff" stroke="#c4b5fd" stroke-width="1.4"/>
       <text x="150" y="499" text-anchor="start" font-size="17" font-weight="700" fill="#5b21b6">Training resumes</text>
       <rect x="151" y="506" width="178" height="42" rx="8" fill="#fff" stroke="#a78bfa" stroke-width="1.25"/>
       <text x="240" y="533" text-anchor="middle" font-size="16" font-weight="700" fill="#5b21b6">Forward</text>
       <rect x="377" y="506" width="178" height="42" rx="8" fill="#fff" stroke="#a78bfa" stroke-width="1.25"/>
       <text x="466" y="533" text-anchor="middle" font-size="16" font-weight="700" fill="#5b21b6">Backward</text>
       <rect x="601" y="506" width="216" height="42" rx="8" fill="#fff" stroke="#a78bfa" stroke-width="1.25"/>
       <text x="709" y="533" text-anchor="middle" font-size="16" font-weight="700" fill="#5b21b6">Optimizer step</text>
       <path d="M329 527H375" stroke="#7c3aed" stroke-width="2.3" marker-end="url(#ckpt-en-train)"/>
       <path d="M555 527H599" stroke="#7c3aed" stroke-width="2.3" marker-end="url(#ckpt-en-train)"/>
       <text x="150" y="581" text-anchor="start" font-size="15" fill="#5b21b6">Wait before updating CPU state still in use by the writer.</text>
       <rect x="891" y="375" width="206" height="226" rx="10" fill="#fff7ed" stroke="#fb923c" stroke-width="1.5"/>
       <path d="M994 356V373" stroke="#ea580c" stroke-width="2.3"/>
       <text x="994" y="405" text-anchor="middle" font-size="17" font-weight="700" fill="#9a3412">Write step 50</text>
       <g transform="translate(8 0)" fill="#ffedd5" stroke="#ea580c" stroke-width="2"><path d="M964 431v33c0 12 44 12 44 0v-33"/><ellipse cx="986" cy="431" rx="22" ry="8"/><path d="M964 442c0 11 44 11 44 0m-44 11c0 11 44 11 44 0" fill="none"/></g>
       <text x="994" y="502" text-anchor="middle" font-size="15" font-weight="700" fill="#9a3412">FSDP I/O thread</text>
       <text x="994" y="528" text-anchor="middle" font-size="14" fill="#9a3412">or</text>
       <text x="994" y="553" text-anchor="middle" font-size="15" font-weight="700" fill="#9a3412">Megatron queue</text>
       <!-- Publication follows a successful poll -->
       <path d="M218 664H470" stroke="#2563eb" stroke-width="2.3" marker-end="url(#ckpt-en-call)"/>
       <text x="344" y="655" text-anchor="middle" font-size="16" font-weight="700" fill="#1e40af">poll()</text>
       <path d="M470 664H750" stroke="#2563eb" stroke-width="2.3" marker-end="url(#ckpt-en-call)"/>
       <text x="610" y="655" text-anchor="middle" font-size="15" font-weight="700" fill="#1e40af">poll_checkpoint()</text>
       <path d="M750 664H994" stroke="#2563eb" stroke-width="2.3" marker-end="url(#ckpt-en-call)"/>
       <text x="872" y="655" text-anchor="middle" font-size="16" font-weight="700" fill="#1e40af">poll()</text>
       <path d="M994 708H750" stroke="#0d9488" stroke-width="2.3" stroke-dasharray="7 5" marker-end="url(#ckpt-en-reply)"/>
       <text x="872" y="699" text-anchor="middle" font-size="16" font-weight="700" fill="#0f766e">True · writes done</text>
       <path d="M750 708H470" stroke="#0d9488" stroke-width="2.3" stroke-dasharray="7 5" marker-end="url(#ckpt-en-reply)"/>
       <text x="610" y="699" text-anchor="middle" font-size="16" font-weight="700" fill="#0f766e">All ranks succeeded</text>
       <text x="610" y="806" text-anchor="middle" font-size="15" fill="#475569">If writes are pending, keep the transaction and poll again.</text>
       <rect x="131" y="729" width="646" height="44" rx="9" fill="#ecfdf5" stroke="#6ee7b7" stroke-width="1.25"/>
       <text x="454" y="757" text-anchor="middle" font-size="16" font-weight="700" fill="#065f46">Remove .in_progress  →  Step 50 ready</text>
       <rect x="790" y="729" width="298" height="44" rx="9" fill="#fef2f2" stroke="#fca5a5" stroke-width="1.25"/>
       <text x="939" y="757" text-anchor="middle" font-size="15" font-weight="700" fill="#b91c1c">On error keep .in_progress</text>
     </svg>
   </div>

Integrate a Runner
------------------

Interfaces to Implement
~~~~~~~~~~~~~~~~~~~~~~~

The runner decides when to save and which components to include. The manager tracks the writes until the checkpoint is ready.

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Integration Point
     - What to Implement
   * - Initialization
     - Give the manager the retention limit. Choose a directory all nodes can read and write.
   * - ``run()``
     - Check the schedule after each update. Call ``close()`` before stopping workers on normal exit, including early stops.
   * - ``_maybe_save_checkpoint(save_model)``
     - Use the schedule and per-step setting to choose when to save.
   * - ``_save_checkpoint(is_temporary)``
     - Open one transaction for all training workers and additional files for the step.
   * - Resume
     - After worker initialization, validate the step directory, load each group from its subdirectory, and restore task progress.
   * - ``_is_complete_checkpoint(path)`` (optional)
     - Check task-specific files when selecting a checkpoint for auto resume. Pass the same predicate as ``is_complete_fn`` for retention.

Implementation Example
~~~~~~~~~~~~~~~~~~~~~~

This example uses an initialized SFT actor group that performs one update per training call. Supply the experiment's ``checkpoints`` directory, training config, and step limit. The example disables validation.

.. code-block:: python

   from pathlib import Path

   from rlinf.utils.runner_utils import (
       CheckpointManager,
       check_progress,
       checkpoint_resume_step,
   )


   class ExampleRunner:
       def __init__(self, actor, root, cfg, max_steps):
           self.actor = actor
           self.root = Path(root)
           self.cfg = cfg
           self.max_steps = max_steps
           self.global_step = 0
           self._checkpoint_manager = CheckpointManager(
               max_ckpt_to_keep=cfg.runner.get("max_ckpt_to_keep"),
           )

       def _maybe_save_checkpoint(self, save_model):
           self._checkpoint_manager.poll()
           if save_model:
               self._save_checkpoint()
           elif self.cfg.runner.get("enable_per_step_save", False):
               self._save_checkpoint(is_temporary=True)

       def _save_checkpoint(self, is_temporary=False):
           path = self.root / f"global_step_{self.global_step}"
           with self._checkpoint_manager.begin_save(
               str(path), self.global_step, is_temporary=is_temporary
           ) as checkpoint:
               checkpoint.save_worker(self.actor, "actor")

       def resume(self, path):
           self.global_step = checkpoint_resume_step(str(path))
           self.actor.load_checkpoint(str(Path(path) / "actor")).wait()

       def run(self):
           while self.global_step < self.max_steps:
               self.actor.run_training().wait()
               self.global_step += 1
               _, save_model, _ = check_progress(
                   self.global_step, self.max_steps, val_check_interval=-1,
                   save_interval=self.cfg.runner.save_interval, limit_val_batches=0,
               )
               self._maybe_save_checkpoint(save_model)
           self._checkpoint_manager.close()

For a fresh run, call ``run()``. To resume, call ``resume(path)`` with the selected step directory before ``run()``.

Call Flow
~~~~~~~~~

1. Call ``poll()`` after every update, even when you skip saving, so the manager can commit a completed checkpoint.
2. Save a permanent checkpoint when ``check_progress()`` requests one. On other steps, save a temporary checkpoint only if ``runner.enable_per_step_save`` is set.
3. ``begin_save()`` waits for the previous step to commit and creates an ``.in_progress`` marker. Call ``save_worker()`` at least once, with a subdirectory relative to the step directory.
4. If all ranks finish synchronously, the manager commits on exit from the block. If any rank has outstanding writes, the manager keeps the transaction pending until the writes finish.

Coordinate Multiple Components
------------------------------

For reasoning PPO, replace the ``with`` block in ``_save_checkpoint()``. The runner also needs the critic, component placement, and training dataloader.

.. code-block:: python

   import torch

   with self._checkpoint_manager.begin_save(
       str(path), self.global_step, is_temporary=is_temporary,
   ) as checkpoint:
       checkpoint.save_worker(self.actor, "actor")
       if self.critic is not None:
           if self.component_placement.is_collocated:
               self.actor.offload_weight_and_optimizer().wait()
           checkpoint.save_worker(self.critic, "critic")

       data_path = path / "data" / "data.pt"
       data_path.parent.mkdir(exist_ok=True)
       torch.save(self.train_dataloader.state_dict(), data_path)

The runner writes the dataloader position to ``data/data.pt`` synchronously before the next training step. The actor and critic may still be writing in the background.

If the groups share GPUs, wait for the actor to capture its snapshot, then offload its state as configured to free GPU memory for the critic.

While the workers write step 50, its directory looks like this.

.. code-block:: text

   global_step_50/
   ├── .in_progress
   ├── actor/
   ├── critic/
   └── data/
       └── data.pt

When resuming, skip any directory that contains ``.in_progress``, even if all expected files exist. The manager removes the marker only after it confirms that all writes succeeded.

Wait for synchronous components inside the transaction. For example, SuperMimic waits for the env to finish saving, then writes ``runner_state.json``.

Manage Completion and Recovery
------------------------------

The manager runs in the runner process and tracks at most one pending async checkpoint. After the transaction block, use the manager to check progress.

.. list-table::
   :header-rows: 1
   :widths: 29 71

   * - Manager API
     - Behavior
   * - ``has_pending``
     - An async save still needs a commit. The writes may already have finished.
   * - ``poll() -> bool``
     - Check progress without waiting for disk writes. Return ``True`` after commit or if nothing is pending.
   * - ``wait() -> None``
     - Wait and commit, keeping the queues for reuse. Call this before reading the saved files immediately.
   * - ``close() -> None``
     - On normal exit, wait and release all async queues used during the run. Commit only if every worker succeeds.
   * - ``abort() -> None``
     - On error, drain and release the queues. Leave the step unpublished with its marker in place.

If the transaction body, ``poll()``, or ``wait()`` raises, the manager calls ``abort()`` and re-raises the original exception.

If training fails outside these operations, the runner leaves any pending checkpoint marked incomplete. If you catch the error and plan to reuse the workers, call ``abort()`` before continuing.

You can resume from a completed checkpoint marked ``.temporary``. Each new commit removes temporary directories with lower step numbers. Permanent saves also apply the retention limit to complete permanent checkpoints. SFT skips both cleanup operations with ``prune=False`` when saving the best model.

Pass the entire ``global_step_<N>`` directory to ``checkpoint_resume_step()``. It parses the step number and rejects paths with an unfinished marker or a missing actor directory. The runner checks any other files the task needs.

For example, reasoning auto resume searches from the highest step down. It requires the actor directory, the data file, and the critic directory if configured. The runner restores the actor, optional critic, and dataloader in that order.

Implement a Training Worker
---------------------------

Interfaces to Implement
~~~~~~~~~~~~~~~~~~~~~~~

Pass the whole training worker group to the transaction. Each rank implements the following methods. Workers that inherit a training backend can use its defaults and add only task-specific state.

.. list-table::
   :header-rows: 1
   :widths: 38 62

   * - Worker API
     - Contract
   * - ``save_checkpoint(...) -> bool``
     - Accept the save directory, step, and keyword argument ``is_temporary``. After capture, return ``True`` for pending writes or ``False`` if all writes finished.
   * - ``poll_checkpoint() -> bool``
     - Return ``True`` when writes finish and ``False`` while they are pending.
   * - ``wait_checkpoint() -> None``
     - Wait for local writes and keep the queue.
   * - ``close_checkpoint() -> None``
     - Wait for writes and release resources.
   * - ``load_checkpoint(load_path)``
     - Restore training state from the group's subdirectory. The runner waits for the whole group to load.

Every rank must return a boolean for save and poll. Raise an exception on write failure. A return value of ``False`` is a valid status.

Implementation Example
~~~~~~~~~~~~~~~~~~~~~~

Suppose every Megatron rank initializes ``self.cursor`` to track the same data position. Put this mixin first in the worker’s base classes. Rank 0 writes the tensor synchronously. Every rank reads it on resume.

.. code-block:: python

   from pathlib import Path

   import torch


   class MegatronCursor:
       def save_checkpoint(self, save_path: str, step: int, is_temporary: bool = False) -> bool:
           pending = super().save_checkpoint(save_path, step, is_temporary=is_temporary)
           if self._rank == 0:
               torch.save(self.cursor, Path(save_path) / "cursor.pt")
           return pending

       def load_checkpoint(self, load_path: str) -> None:
           super().load_checkpoint(load_path)
           path = Path(load_path) / "cursor.pt"
           self.cursor.copy_(torch.load(path, map_location="cpu", weights_only=True))

Call Flow
~~~~~~~~~

1. The transaction calls the group and waits for the save RPC to return one boolean per rank. Background writes can still be running.
2. Return the parent method's result when overriding a save. If any rank reports pending writes, the manager tracks the group until every rank finishes.
3. On resume, load the parent's training state before restoring the cursor from the same directory.

Add State to an FSDP Worker
---------------------------

Interfaces to Implement
~~~~~~~~~~~~~~~~~~~~~~~

Use the defaults for a single primary model. Override the following hooks only for additional state.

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

Implementation Example
~~~~~~~~~~~~~~~~~~~~~~

Here the actor owns the critic, which has its own optimizer and no scheduler. The relative model path ``critic`` maps to ``actor/critic/`` under the step directory.

Each rank tracks the next sample with a scalar CPU tensor. Save the following mixin as ``policy_state.py``.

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

Put the mixin before ``EmbodiedFSDPActor`` in the worker's base classes or put the three methods directly on the worker.

Each ``ModelCheckpoint`` groups a path, model, optimizers, and schedulers. Pass an empty list for an absent optimizer or scheduler. The default format is ``dcp``. Set ``checkpoint_format="local_shard"`` for rank-local files with the same topology on resume. The critic still gets training shards with ``export_full_weights=False``.

Call Flow
~~~~~~~~~

1. Return all components in the same order on every rank. Paths must be unique, relative to the worker directory, and stable across steps. The root ``.`` uses the manager's offload policy and EMA settings. An override replaces the entire component list. To keep the default model and add another, append to ``super().get_checkpoint_components()``.
2. The framework saves each component, then snapshots extra state. Each rank writes its own cursor. For a shared file, only one rank returns the entry. All ranks still participate in any collective used to gather the values.
3. The framework calls the asset hook. Finish writing custom files before returning and let write errors propagate.
4. On resume, the framework restores all components and the primary model's EMA before calling the extra state hook. The example requires a cursor file for each rank.

For multiple optimizers, see ``rlinf/workers/actor/fsdp_sac_policy_worker.py``. For separate network directories, see ``rlinf/workers/actor/fsdp_iql_policy_worker.py``.

How Backends Protect Snapshots
------------------------------

An FSDP worker declares each model with ``ModelCheckpoint``. The backend creates the writer and owns the queue. Use the following classes when extending a backend.

.. list-table::
   :header-rows: 1
   :widths: 36 64

   * - Class
     - Responsibility
   * - ``Checkpoint``
     - Convert FSDP training state to and from dictionaries, including the model, optimizers, schedulers, FSDP version, and random number generator state.
   * - ``CheckpointWriter``
     - Write one FSDP save. Relative paths distinguish training shards, EMA, full weights, and extra files.
   * - ``FSDPAsyncStagingPool``
     - Reuse CPU buffers by path. Finish device copies before the background thread reads them.
   * - ``FSDPCheckpointTask``
     - Run writes in order on one background thread. Distributed checkpointing (DCP) uses a separate Gloo process group.
   * - ``_CpuOffloadStaging``
     - Reuse synchronized CPU buffers for Megatron weights and optimizer state. Wait before overwriting them.
   * - ``MegatronCheckpointTask``
     - Poll, drain, and release Megatron's native distributed checkpoint queue. Megatron-Bridge still exports Hugging Face weights synchronously.

Both async tasks inherit ``CheckpointTask``. The worker delegates progress checks, waits, and shutdown to the task’s ``poll()``, ``wait()``, and ``close()``. The base class records write errors and raises them again on subsequent polls and waits.

For a new backend, set ``pending`` to ``True`` when submitting async work. Implement ``_drain(blocking)`` to report whether the queue is empty. A successful blocking wait must return true. Release resources in ``_release()``, which runs even if waiting fails.

Forward and backward passes can overlap disk writes. FSDP copies scalar CPU counters. If a snapshot borrows non-scalar CPU optimizer tensors, the framework checks that optimizer before ``optimizer.step()``. It waits if the optimizer still holds any non-scalar CPU tensors and skips the wait if device tensors have replaced them all.

Megatron also waits before updating a hybrid optimizer with CPU sub-optimizers. Declare every optimizer in the FSDP worker and use ``optimizer_step()`` for updates in Megatron.

.. warning::

   Call ``self.wait_checkpoint()`` before modifying shared state in place outside the normal optimizer update.

Verify Cursor Recovery on CPU
------------------------------

With RLinf installed, run this command in the directory containing ``policy_state.py``. It saves the cursor, resets it to zero, then reloads it.

.. code-block:: bash

   python - <<'PY'
   from pathlib import Path
   from tempfile import TemporaryDirectory

   import torch
   from policy_state import PolicyState

   worker = PolicyState()
   worker._rank = 0
   worker.cursor = torch.tensor(17)
   with TemporaryDirectory() as root:
       for name, state in worker.get_checkpoint_state(50).items():
           torch.save(state, Path(root) / name)
       worker.cursor.zero_()
       worker.load_checkpoint_state(root)
       assert worker.cursor.item() == 17
       print(worker.cursor.item())
   PY

Expected output

.. code-block:: text

   17

After resuming training, check that both optimizer step counts match the saved values and each rank reads the expected next sample.
