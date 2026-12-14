Checkpoint Design and Integration
=================================

A checkpoint brings the model, optimizer, and data cursor back to the same training step. In PPO, the runner coordinates the actor and critic if they run in separate worker groups. If one FSDP worker owns both networks, declare both models on that worker. For save intervals, async configuration, and resume commands, see :doc:`../guides/resume`.

Responsibilities by Layer
-------------------------

Choose the extension point based on who owns the state. Synchronous and asynchronous saves use the same interfaces.

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - Layer
     - Interface or Class
     - Responsibility
   * - Training loop
     - Runner save and resume methods
     - Choose the step and directory, order worker calls, and save task progress.
   * - Across steps
     - ``CheckpointManager`` (``rlinf/utils/runner_utils.py``)
     - Track pending writes, commit completed checkpoints, and prune older ones.
   * - One save
     - ``CheckpointTransaction`` (``rlinf/utils/runner_utils.py``)
     - Track worker groups for one save and pass the same step and temporary flag to each group.
   * - Training component
     - Actor or critic worker
     - Save and restore rank-local state and report write status to the runner.
   * - Training backend
     - ``FSDPModelManager`` (``rlinf/hybrid_engines/fsdp/fsdp_model_manager.py``) and ``MegatronModelManager`` (``rlinf/hybrid_engines/megatron/megatron_model_manager.py``)
     - Implement worker save and load hooks and protect snapshots from later updates.
   * - Background writes
     - ``CheckpointTask`` (``rlinf/utils/checkpoint.py``)
     - Drive a process-local queue and report completion or write errors to the worker.

After step N finishes training and queues its snapshots, training on step N+1 can overlap disk writes. The timeline below shows the first poll confirming completion.

.. raw:: html

   <div style="overflow-x:auto;margin:1.25rem 0">
     <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 966" width="100%" role="img" aria-label="Step N finishes training, workers queue snapshots and report pending writes, step N+1 training overlaps disk I/O, and the manager commits step N after all ranks succeed." font-family="Arial, 'PingFang SC', 'Microsoft YaHei', 'Noto Sans CJK SC', sans-serif" style="display:block;min-width:780px">
       <defs>
         <marker id="ckpt-en-call" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 1 L10 5 L0 9Z" fill="#2563eb"/></marker>
         <marker id="ckpt-en-reply" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 1 L10 5 L0 9Z" fill="#0d9488"/></marker>
         <marker id="ckpt-en-queue" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 1 L10 5 L0 9Z" fill="#ea580c"/></marker>
         <marker id="ckpt-en-train" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 1 L10 5 L0 9Z" fill="#7c3aed"/></marker>
       </defs>
       <rect x="2" y="2" width="1116" height="962" rx="17" fill="#fff" stroke="#dbe3ed" stroke-width="1.5"/>
       <text x="26" y="40" text-anchor="start" font-size="23" font-weight="700" fill="#0f172a">Async Checkpoint Timeline</text>
       <path d="M641 34H675" fill="none" stroke="#2563eb" stroke-width="2.3" marker-end="url(#ckpt-en-call)"/>
       <text x="685" y="39" text-anchor="start" font-size="15" fill="#475569">Call</text>
       <path d="M753 34H787" fill="none" stroke="#0d9488" stroke-width="2.3" stroke-dasharray="7 5" marker-end="url(#ckpt-en-reply)"/>
       <text x="797" y="39" text-anchor="start" font-size="15" fill="#475569">Return</text>
       <path d="M891 34H925" fill="none" stroke="#ea580c" stroke-width="2.3" marker-end="url(#ckpt-en-queue)"/>
       <text x="935" y="39" text-anchor="start" font-size="15" fill="#475569">Background I/O</text>
       <!-- Runner, transaction, worker group and per-rank queue -->
       <rect x="118" y="68" width="200" height="64" rx="10" fill="#eef2ff" stroke="#4f46e5" stroke-width="1.6"/>
       <text x="218" y="94" text-anchor="middle" font-size="18" font-weight="700" fill="#312e81">Runner</text>
       <text x="218" y="117" text-anchor="middle" font-size="14.5" fill="#312e81">Training loop</text>
       <rect x="338" y="68" width="264" height="64" rx="10" fill="#eff6ff" stroke="#2563eb" stroke-width="1.6"/>
       <text x="470" y="94" text-anchor="middle" font-size="18" font-weight="700" fill="#1e40af">CheckpointManager</text>
       <text x="470" y="117" text-anchor="middle" font-size="14.5" fill="#1e40af">CheckpointTransaction</text>
       <rect x="631" y="68" width="238" height="64" rx="10" fill="#f0fdfa" stroke="#0d9488" stroke-width="1.6"/>
       <text x="750" y="94" text-anchor="middle" font-size="18" font-weight="700" fill="#0f766e">Actor / Critic Worker</text>
       <text x="750" y="117" text-anchor="middle" font-size="14.5" fill="#0f766e">Snapshot on each rank</text>
       <rect x="889" y="68" width="210" height="64" rx="10" fill="#fff7ed" stroke="#ea580c" stroke-width="1.6"/>
       <text x="994" y="94" text-anchor="middle" font-size="18" font-weight="700" fill="#9a3412">CheckpointTask</text>
       <text x="994" y="117" text-anchor="middle" font-size="14.5" fill="#9a3412">Process-local queue</text>
       <!-- Phase bands -->
       <rect x="18" y="148" width="1084" height="112" rx="12" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1.25"/>
       <rect x="18" y="148" width="90" height="112" rx="11" fill="#e0e7ff" stroke="#c7d2fe" stroke-width="1.25"/>
       <text x="63" y="199" text-anchor="middle" font-size="16" font-weight="700" fill="#3730a3">Step N</text>
       <text x="63" y="221" text-anchor="middle" font-size="14" fill="#3730a3">Train</text>
       <rect x="18" y="270" width="1084" height="308" rx="12" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1.25"/>
       <rect x="18" y="270" width="90" height="308" rx="11" fill="#dbeafe" stroke="#bfdbfe" stroke-width="1.25"/>
       <text x="63" y="418" text-anchor="middle" font-size="16" font-weight="700" fill="#1e40af">Step N</text>
       <text x="63" y="442" text-anchor="middle" font-size="14" fill="#1e40af">Capture</text>
       <rect x="18" y="588" width="1084" height="150" rx="12" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1.25"/>
       <rect x="18" y="588" width="90" height="150" rx="11" fill="#ede9fe" stroke="#ddd6fe" stroke-width="1.25"/>
       <text x="63" y="658" text-anchor="middle" font-size="16" font-weight="700" fill="#5b21b6">Step N+1</text>
       <text x="63" y="682" text-anchor="middle" font-size="14" fill="#5b21b6">Overlap</text>
       <rect x="18" y="748" width="1084" height="200" rx="12" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1.25"/>
       <rect x="18" y="748" width="90" height="200" rx="11" fill="#ccfbf1" stroke="#99f6e4" stroke-width="1.25"/>
       <text x="63" y="843" text-anchor="middle" font-size="16" font-weight="700" fill="#0f766e">Step N</text>
       <text x="63" y="867" text-anchor="middle" font-size="14" fill="#0f766e">Commit</text>
       <!-- Lifelines -->
       <path d="M218 132V882" fill="none" stroke="#a5b4fc" stroke-width="1.7" stroke-dasharray="6 5"/>
       <path d="M470 132V882" fill="none" stroke="#93c5fd" stroke-width="1.7" stroke-dasharray="6 5"/>
       <path d="M750 132V882" fill="none" stroke="#5eead4" stroke-width="1.7" stroke-dasharray="6 5"/>
       <path d="M994 132V882" fill="none" stroke="#fdba74" stroke-width="1.7" stroke-dasharray="6 5"/>
       <!-- Phase 1: Step N Train -->
       <rect x="131" y="162" width="713" height="84" rx="10" fill="#f5f3ff" stroke="#c4b5fd" stroke-width="1.4"/>
       <text x="150" y="185" text-anchor="start" font-size="17" font-weight="700" fill="#5b21b6">Step N training update</text>
       <rect x="151" y="194" width="178" height="40" rx="8" fill="#fff" stroke="#a78bfa" stroke-width="1.25"/>
       <text x="240" y="220" text-anchor="middle" font-size="16" font-weight="700" fill="#5b21b6">Forward</text>
       <rect x="377" y="194" width="178" height="40" rx="8" fill="#fff" stroke="#a78bfa" stroke-width="1.25"/>
       <text x="466" y="220" text-anchor="middle" font-size="16" font-weight="700" fill="#5b21b6">Backward</text>
       <rect x="601" y="194" width="216" height="40" rx="8" fill="#fff" stroke="#a78bfa" stroke-width="1.25"/>
       <text x="709" y="220" text-anchor="middle" font-size="16" font-weight="700" fill="#5b21b6">Optimizer step</text>
       <path d="M329 214H375" fill="none" stroke="#7c3aed" stroke-width="2.3" marker-end="url(#ckpt-en-train)"/>
       <path d="M555 214H599" fill="none" stroke="#7c3aed" stroke-width="2.3" marker-end="url(#ckpt-en-train)"/>
       <rect x="891" y="174" width="206" height="60" rx="9" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.25" stroke-dasharray="5 4"/>
       <text x="994" y="199" text-anchor="middle" font-size="15.5" font-weight="700" fill="#64748b">Idle</text>
       <text x="994" y="221" text-anchor="middle" font-size="13.5" fill="#64748b">(or finishing step N-1)</text>
       <!-- Phase 2: Step N Capture -->
       <path d="M218 308H470" fill="none" stroke="#2563eb" stroke-width="2.3" marker-end="url(#ckpt-en-call)"/>
       <text x="344" y="299" text-anchor="middle" font-size="16" font-weight="700" fill="#1e40af">poll()</text>
       <path d="M218 324 H416 V358 H222" fill="none" stroke="#2563eb" stroke-width="2.2" marker-end="url(#ckpt-en-call)"/>
       <rect x="240" y="329" width="156" height="24" rx="6" fill="#eff6ff" stroke="#bfdbfe" stroke-width="1"/>
       <text x="318" y="346" text-anchor="middle" font-size="14.5" font-weight="700" fill="#1e40af">_save_checkpoint()</text>
       <path d="M218 396H470" fill="none" stroke="#2563eb" stroke-width="2.3" marker-end="url(#ckpt-en-call)"/>
       <text x="344" y="387" text-anchor="middle" font-size="16" font-weight="700" fill="#1e40af">begin_save()</text>
       <path d="M218 440H470" fill="none" stroke="#2563eb" stroke-width="2.3" marker-end="url(#ckpt-en-call)"/>
       <text x="344" y="431" text-anchor="middle" font-size="16" font-weight="700" fill="#1e40af">save_worker()</text>
       <path d="M470 440H750" fill="none" stroke="#2563eb" stroke-width="2.3" marker-end="url(#ckpt-en-call)"/>
       <text x="610" y="431" text-anchor="middle" font-size="16" font-weight="700" fill="#1e40af">save_checkpoint()</text>
       <rect x="490" y="366" width="236" height="40" rx="8" fill="#eff6ff" stroke="#bfdbfe" stroke-width="1.25"/>
       <text x="608" y="391" text-anchor="middle" font-size="14.5" font-weight="700" fill="#1e40af">Create .in_progress marker</text>
       <rect x="540" y="282" width="535" height="68" rx="9" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.25"/>
       <text x="562" y="309" text-anchor="start" font-size="16" font-weight="700" fill="#0f766e">FSDP</text>
       <text x="688" y="309" text-anchor="start" font-size="15" fill="#0f172a">Collect declared ModelCheckpoint state</text>
       <text x="562" y="335" text-anchor="start" font-size="16" font-weight="700" fill="#0f766e">Megatron</text>
       <text x="688" y="335" text-anchor="start" font-size="15" fill="#0f172a">Prepare distributed training state</text>
       <path d="M750 478H994" fill="none" stroke="#ea580c" stroke-width="2.3" marker-end="url(#ckpt-en-queue)"/>
       <text x="872" y="469" text-anchor="middle" font-size="16" font-weight="700" fill="#9a3412">Enqueue snapshot</text>
       <path d="M750 536H470" fill="none" stroke="#0d9488" stroke-width="2.3" stroke-dasharray="7 5" marker-end="url(#ckpt-en-reply)"/>
       <text x="610" y="527" text-anchor="middle" font-size="16" font-weight="700" fill="#0f766e">True · writes pending</text>
       <path d="M470 564H218" fill="none" stroke="#0d9488" stroke-width="2.3" stroke-dasharray="7 5" marker-end="url(#ckpt-en-reply)"/>
       <text x="344" y="555" text-anchor="middle" font-size="16" font-weight="700" fill="#0f766e">Exit block, save pending</text>
       <!-- Phase 3: Step N+1 Overlap & Background Write -->
       <rect x="131" y="600" width="713" height="125" rx="10" fill="#f5f3ff" stroke="#c4b5fd" stroke-width="1.4"/>
       <text x="150" y="623" text-anchor="start" font-size="17" font-weight="700" fill="#5b21b6">Step N+1 training resumes</text>
       <rect x="151" y="630" width="178" height="42" rx="8" fill="#fff" stroke="#a78bfa" stroke-width="1.25"/>
       <text x="240" y="657" text-anchor="middle" font-size="16" font-weight="700" fill="#5b21b6">Forward</text>
       <rect x="377" y="630" width="178" height="42" rx="8" fill="#fff" stroke="#a78bfa" stroke-width="1.25"/>
       <text x="466" y="657" text-anchor="middle" font-size="16" font-weight="700" fill="#5b21b6">Backward</text>
       <rect x="601" y="630" width="216" height="42" rx="8" fill="#fff" stroke="#a78bfa" stroke-width="1.25"/>
       <text x="709" y="657" text-anchor="middle" font-size="16" font-weight="700" fill="#5b21b6">Optimizer step</text>
       <path d="M329 651H375" fill="none" stroke="#7c3aed" stroke-width="2.3" marker-end="url(#ckpt-en-train)"/>
       <path d="M555 651H599" fill="none" stroke="#7c3aed" stroke-width="2.3" marker-end="url(#ckpt-en-train)"/>
       <text x="150" y="705" text-anchor="start" font-size="15" fill="#5b21b6">Wait before updating CPU state still in use by the writer.</text>
       <rect x="891" y="497" width="206" height="228" rx="10" fill="#fff7ed" stroke="#fb923c" stroke-width="1.5"/>
       <path d="M994 478V497" fill="none" stroke="#ea580c" stroke-width="2.3"/>
       <text x="994" y="527" text-anchor="middle" font-size="17" font-weight="700" fill="#9a3412">Write step N</text>
       <g transform="translate(8 122)" fill="#ffedd5" stroke="#ea580c" stroke-width="2"><path d="M964 431v33c0 12 44 12 44 0v-33"/><ellipse cx="986" cy="431" rx="22" ry="8"/><path d="M964 442c0 11 44 11 44 0m-44 11c0 11 44 11 44 0" fill="none"/></g>
       <text x="994" y="624" text-anchor="middle" font-size="15" font-weight="700" fill="#9a3412">FSDP I/O thread</text>
       <text x="994" y="650" text-anchor="middle" font-size="14" fill="#9a3412">or</text>
       <text x="994" y="675" text-anchor="middle" font-size="15" font-weight="700" fill="#9a3412">Megatron queue</text>
       <!-- Phase 4: Step N Commit -->
       <path d="M218 788H470" fill="none" stroke="#2563eb" stroke-width="2.3" marker-end="url(#ckpt-en-call)"/>
       <text x="344" y="779" text-anchor="middle" font-size="16" font-weight="700" fill="#1e40af">poll()</text>
       <path d="M470 788H750" fill="none" stroke="#2563eb" stroke-width="2.3" marker-end="url(#ckpt-en-call)"/>
       <text x="610" y="779" text-anchor="middle" font-size="15" font-weight="700" fill="#1e40af">poll_checkpoint()</text>
       <path d="M750 788H994" fill="none" stroke="#2563eb" stroke-width="2.3" marker-end="url(#ckpt-en-call)"/>
       <text x="872" y="779" text-anchor="middle" font-size="16" font-weight="700" fill="#1e40af">poll()</text>
       <path d="M994 832H750" fill="none" stroke="#0d9488" stroke-width="2.3" stroke-dasharray="7 5" marker-end="url(#ckpt-en-reply)"/>
       <text x="872" y="823" text-anchor="middle" font-size="16" font-weight="700" fill="#0f766e">True · writes done</text>
       <path d="M750 832H470" fill="none" stroke="#0d9488" stroke-width="2.3" stroke-dasharray="7 5" marker-end="url(#ckpt-en-reply)"/>
       <text x="610" y="823" text-anchor="middle" font-size="16" font-weight="700" fill="#0f766e">All ranks succeeded</text>
       <rect x="131" y="853" width="646" height="44" rx="9" fill="#ecfdf5" stroke="#6ee7b7" stroke-width="1.25"/>
       <text x="454" y="881" text-anchor="middle" font-size="16" font-weight="700" fill="#065f46">Remove .in_progress  →  Step N ready</text>
       <rect x="790" y="853" width="298" height="44" rx="9" fill="#fef2f2" stroke="#fca5a5" stroke-width="1.25"/>
       <text x="939" y="881" text-anchor="middle" font-size="15" font-weight="700" fill="#b91c1c">On error keep .in_progress</text>
       <text x="610" y="930" text-anchor="middle" font-size="15" fill="#475569">If writes are pending, keep the transaction and poll again.</text>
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
       data_path.parent.mkdir(parents=True, exist_ok=True)
       torch.save(self.train_dataloader.state_dict(), data_path)

The runner writes the dataloader position to ``data/data.pt`` synchronously before the next training step. The actor and critic may still be writing in the background.

If the groups share GPUs, wait for the actor to capture its snapshot, then offload its state as configured to free GPU memory for the critic.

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

If the transaction body, ``poll()``, or ``wait()`` raises an exception, the manager calls ``abort()`` and re-raises it.

If training fails outside these operations, any pending checkpoint keeps its ``.in_progress`` marker. If you catch the error and plan to reuse the workers, call ``abort()`` before continuing.

Completed checkpoints marked ``.temporary`` remain resumable until the next commit deletes temporary directories with lower step numbers. Permanent commits also prune older complete permanent checkpoints beyond ``max_ckpt_to_keep``. Pass ``prune=False`` to ``begin_save()`` when you want to skip both cleanup steps (for example, when saving a best model).

Pass the entire ``global_step_<N>`` directory to ``checkpoint_resume_step()``. It parses the step number and rejects paths that still contain ``.in_progress`` or lack an ``actor/`` directory, leaving task-specific file checks to the runner.

On resume in reasoning PPO, restore the actor, optional critic, and dataloader in that order.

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

Every rank must return a boolean for save and poll. Raise an exception on write failure; returning ``False`` indicates status (already finished in ``save_checkpoint``, or still pending in ``poll_checkpoint``), not an error.

Implementation Example
~~~~~~~~~~~~~~~~~~~~~~

Suppose every Megatron rank initializes ``self.cursor`` to track the same data position. Put this mixin first in the worker's base classes. Rank 0 writes the tensor synchronously. Every rank reads it on resume.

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
   * - Counters, data cursors, or other state dicts
     - ``get_checkpoint_state(step)`` (async when enabled)
     - Read the files in ``load_checkpoint_state(load_path)``.
   * - Assets with a custom format, such as replay buffers
     - ``save_checkpoint_assets(save_path)`` (synchronous)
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

Each ``ModelCheckpoint`` groups a path, model, optimizers, and schedulers. Pass an empty list for an absent optimizer or scheduler. The default format is ``dcp``. Set ``checkpoint_format="local_shard"`` for rank-local files with the same topology on resume. ``export_full_weights=False`` skips only the full-weight export; the critic still saves training shards.

Call Flow
~~~~~~~~~

1. Return all components in the same order on every rank, using unique relative paths that stay constant across steps. The root ``"."`` inherits the manager's offload policy and EMA settings. Overriding this method replaces the default list, so append to ``super().get_checkpoint_components()`` if you want to keep the primary model.
2. After saving each component, the framework snapshots the ``{relative_filename: state_dict}`` entries returned by ``get_checkpoint_state(step)`` to CPU and writes them with ``torch.save`` (asynchronously when ``async_save`` is enabled). Each rank writes its own cursor file here; for a shared file, only one rank returns the entry while all ranks still join any collective needed to gather the data.
3. Next, the framework calls ``save_checkpoint_assets(save_path)`` synchronously before ``save_checkpoint()`` returns. Use this hook for custom file formats such as replay buffers or JSON metadata, finish writing before returning, and let write errors propagate.
4. On resume, the framework restores all components and the primary model's EMA before calling ``load_checkpoint_state(load_path)``. The example requires a cursor file for each rank.

For multiple optimizers, see ``rlinf/workers/actor/fsdp_sac_policy_worker.py``. For separate network directories, see ``rlinf/workers/actor/fsdp_iql_policy_worker.py``.

How Backends Protect Snapshots
------------------------------

The FSDP and Megatron async tasks inherit ``CheckpointTask`` (``rlinf/utils/checkpoint.py``). Each worker delegates progress checks, waits, and shutdown to the task's ``poll()``, ``wait()``, and ``close()``, and the base class records write errors and re-raises them on subsequent polls and waits.

To add a new backend, set ``pending = True`` when submitting async work and implement ``_drain(blocking)`` to report whether the queue is empty (a successful blocking wait must return ``True``). Release resources in ``_release()``, which runs even if waiting fails.

Forward and backward passes overlap disk writes, and the backend automatically waits before ``optimizer.step()`` if the background writer still reads CPU optimizer tensors. To keep that protection active, declare every optimizer in your FSDP worker and run Megatron updates through ``optimizer_step()``.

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
