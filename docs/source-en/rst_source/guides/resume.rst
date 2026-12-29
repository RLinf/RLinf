Resume Training
===============

Configure periodic and per-step checkpoints, enable asynchronous saving, and resume interrupted runs from the latest complete step. Start with a working training config; for multi-node jobs, use a shared filesystem path that every node can read and write.

Set the Save Schedule
---------------------

Per-step temporary checkpoints and asynchronous saving apply to reasoning and agent runs (``runner.task_type: reasoning``). Other task types use ``runner.save_interval`` and ``runner.max_ckpt_to_keep``.

Add these settings to your runner config to save a periodic checkpoint every 50 steps, keep the latest 3 complete periodic checkpoints, and write a temporary checkpoint on every step in between. When validation is enabled, set ``runner.save_interval`` to a multiple of ``runner.val_check_interval``.

.. code-block:: yaml

   runner:
     save_interval: 50
     max_ckpt_to_keep: 3
     enable_per_step_save: true

When ``runner.save_interval`` is positive, RLinf also saves a periodic checkpoint on the final step. Set ``runner.max_ckpt_to_keep`` to ``null`` or ``<= 0`` to keep all periodic checkpoints. Temporary checkpoints support full training resume, skip inference-weight exports, and do not count toward ``runner.max_ckpt_to_keep``. RLinf deletes older temporary checkpoints only after a later save succeeds.

Enable Asynchronous Saving
--------------------------

Choose the actor config for your training backend. To keep the defaults, copy only the lines before the first comment. For a separate Megatron critic, apply the same settings under ``critic.megatron``.

.. tab-set::

   .. tab-item:: Megatron
      :sync: megatron

      .. code-block:: yaml

         actor:
           megatron:
             use_dist_ckpt: true
             ckpt_format: torch_dist
             async_save: true

             # Optional settings shown with their defaults
             async_strategy: mcore
             ckpt_fully_parallel_save: false
             ckpt_fully_parallel_save_process_group: dp
             ckpt_assume_constant_structure: false
             save_hf_ckpt: true

             # Used only when loading a distributed checkpoint
             dist_ckpt_strictness: assume_ok_unexpected

      Enabling ``use_dist_ckpt`` defaults ``ckpt_format`` to ``torch_dist``; update any existing ``ckpt_format: torch`` setting to match.

      Megatron-Bridge exports Hugging Face weights synchronously on periodic saves. Set ``actor.megatron.save_hf_ckpt`` to ``false`` if you only need training checkpoints for resume.

   .. tab-item:: FSDP / FSDP2
      :sync: fsdp

      .. code-block:: yaml

         actor:
           fsdp_config:
             async_save: true

             # Optional settings shown with their defaults
             async_save_pinned_memory: true
             async_save_thread_count: 1
             save_full_model_weights: true

      Enable asynchronous saving only for FSDP actors using PyTorch Distributed Checkpoint (DCP). Keep it disabled for FSDP critics and rank-local checkpoints. With EMA enabled, RLinf saves synchronously.

      On periodic saves, rank 0 exports full weights synchronously before any rank writes its DCP shards. Set ``actor.fsdp_config.save_full_model_weights`` to ``false`` to skip this export and reduce host memory use on rank 0; you can extract weights from the DCP shards later with :doc:`convertor`.

      Each rank stages a CPU snapshot before writing shards in the background, so leave enough host memory for a copy of the model and optimizer state even with CPU offload enabled. StreamedAdamW avoids this extra copy by writing from its host state in place, and the next optimizer step waits for that write to finish.

Background writes overlap with the next rollout and training steps, and each new save waits for the previous write to finish. On normal completion or early stop, RLinf finishes any pending write before stopping workers; on a training failure, it aborts pending writes so incomplete snapshots are never marked complete.

If storage I/O stalls every step, disable ``runner.enable_per_step_save`` or raise ``actor.fsdp_config.async_save_thread_count`` for FSDP. See :doc:`basic_config` and :doc:`agentic_config` for all runner and backend options.

Checkpoint Layout
-----------------

RLinf saves each step under ``checkpoints/global_step_<N>``, where ``N`` is the number of completed training steps. Keep the entire step directory when resuming training; to export inference weights, see :doc:`convertor`.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Task
     - Checkpoint root
   * - Embodied RL, Offline RL, SFT, SuperMimic, ReFL
     - ``${runner.logger.log_path}/${runner.logger.experiment_name}/checkpoints``
   * - Reasoning, Agent, and Coding Online RL
     - ``${runner.output_dir}/${runner.experiment_name}/checkpoints``

Select your training backend and checkpoint format below to inspect the directory layout.

.. tab-set::

   .. tab-item:: Megatron
      :sync: megatron

      Megatron writes checkpoints in either standard ``torch`` format or distributed ``torch_dist`` format depending on ``actor.megatron.use_dist_ckpt``.

      .. tab-set::

         .. tab-item:: Standard (torch)

            With ``use_dist_ckpt: false`` and ``ckpt_format: torch``, Megatron saves per-rank files under ``mp_rank_*`` (shown below for two tensor-parallel ranks):

            .. code-block:: text

               logs/grpo-1.5b/checkpoints/
               ├── global_step_50/
               │   ├── actor/
               │   │   ├── iter_0000050/
               │   │   │   ├── mp_rank_00/
               │   │   │   │   ├── distrib_optim.pt
               │   │   │   │   └── model_optim_rng.pt
               │   │   │   └── mp_rank_01/
               │   │   │       ├── distrib_optim.pt
               │   │   │       └── model_optim_rng.pt
               │   │   └── latest_checkpointed_iteration.txt
               │   └── data/
               │       └── data.pt
               └── global_step_100/
                   └── …

            * **Sharded weights**: Files inside ``mp_rank_*`` follow the Megatron model-parallel layout, and each GPU reloads its own slice.
            * **Optimizer and RNG state**: ``distrib_optim.pt`` and ``model_optim_rng.pt`` capture distributed optimizer parameters and random-number generator state for reproducible resumption.
            * **Data sampler**: ``data/data.pt`` stores the dataloader state so samples are neither skipped nor repeated.

         .. tab-item:: Distributed (torch_dist)

            With ``use_dist_ckpt: true`` and ``ckpt_format: torch_dist`` (required for ``async_save: true``), Megatron stores sharded tensors in PyTorch distributed checkpoint files under ``iter_<step>`` (shown below for two ranks):

            .. code-block:: text

               logs/grpo-1.5b/checkpoints/
               ├── global_step_50/
               │   ├── actor/
               │   │   ├── iter_0000050/
               │   │   │   ├── .metadata
               │   │   │   ├── __0_0.distcp
               │   │   │   ├── __1_0.distcp
               │   │   │   ├── common.pt
               │   │   │   └── metadata.json
               │   │   └── latest_checkpointed_iteration.txt
               │   └── data/
               │       └── data.pt
               └── global_step_100/
                   └── …

            * **Sharded tensors**: The ``.distcp`` files store sharded model weights and distributed optimizer state, indexed by ``.metadata`` and ``metadata.json``.
            * **Shared state**: ``common.pt`` holds shared training metadata, scheduler state, and RNG state; ``latest_checkpointed_iteration.txt`` tracks the saved iteration.
            * **Data sampler and exports**: ``data/data.pt`` stores the dataloader state. With Megatron-Bridge and ``actor.megatron.save_hf_ckpt: true``, periodic saves also write Hugging Face inference weights under ``actor/hf_checkpoint/``.

   .. tab-item:: FSDP / FSDP2
      :sync: fsdp

      FSDP and FSDP2 use either PyTorch Distributed Checkpoint (DCP) or a per-rank ``local_shard`` checkpoint, depending on the actor worker.

      .. tab-set::

         .. tab-item:: Distributed (DCP)

            By default, FSDP writes distributed shards under ``actor/dcp_checkpoint/``:

            .. code-block:: text

               experiment_name/checkpoints/
               ├── global_step_50/
               │   └── actor/
               │       ├── dcp_checkpoint/
               │       │   ├── __0_0.distcp
               │       │   ├── __1_0.distcp
               │       │   ├── __2_0.distcp
               │       │   └── __3_0.distcp
               │       └── model_state_dict/
               │           └── full_weights.pt
               └── global_step_100/
                   └── …

            DCP stores model, optimizer, scheduler, and RNG state across the ``.distcp`` files. On periodic saves, RLinf exports ``model_state_dict/full_weights.pt`` unless ``actor.fsdp_config.save_full_model_weights`` is ``false``.

            With EMA enabled, RLinf also saves ``actor/ema_checkpoint/``, writes EMA weights to ``full_weights.pt``, and keeps live training weights in ``raw_full_weights.pt``. Resume training from the complete ``global_step_<N>`` directory to restore the full training state.

         .. tab-item:: Rank-Local (local_shard)

            Some workers save one file per rank instead. SAC and DAgger select ``local_shard`` when ``actor.fsdp_config.use_orig_params`` is ``true``, while IQL uses it for its policy, critic, and value models. For example, a two-rank SAC actor directory contains:

            .. code-block:: text

               global_step_50/actor/
               └── local_shard_checkpoint/
                   ├── checkpoint_rank_0.pt
                   └── checkpoint_rank_1.pt

            Each file contains that rank's model shards, optimizer state, scheduler state, and RNG state. FSDP2 restores the saved local tensors into the current model's distributed parameters, including parameters split unevenly across ranks.

            Keep the same model, FSDP version, world size, sharding configuration, and rank-to-shard mapping when resuming from this format, as ``local_shard`` does not redistribute shards for a different topology. Preserve every rank file and point ``runner.resume_dir`` at the step directory; the worker selects the checkpoint format automatically.

Choose a Complete Checkpoint
----------------------------

Suppose a reasoning job stops while step 52 is still writing. Inspect hidden markers with ``ls -la`` inside each step directory to choose the latest complete snapshot.

.. list-table::
   :header-rows: 1
   :widths: 28 32 40

   * - Directory
     - Markers
     - Action
   * - ``global_step_50``
     - None, all files present
     - Keep as a periodic checkpoint.
   * - ``global_step_51``
     - Only ``.temporary``, all files present
     - Resume here; this is the latest complete snapshot.
   * - ``global_step_52``
     - Contains ``.in_progress``
     - Skip this incomplete save.

.. warning::

   Do not delete ``.in_progress`` manually. Other ranks or workers may still have unfinished writes even if some weight files exist, and removing the marker bypasses RLinf's resume validation.

Restart the Job
---------------

Set ``runner.resume_dir`` to the full step directory in YAML or via a ``runner.resume_dir=...`` CLI override. For the example above, point to ``global_step_51``:

.. code-block:: yaml

   runner:
     resume_dir: ${runner.output_dir}/${runner.experiment_name}/checkpoints/global_step_51

For multi-node jobs, make sure Ray is running across all nodes, then run the same ``rlinf train`` command. RLinf restores model shards, optimizer, learning rate scheduler, RNG, and dataloader state, and continues from the saved step. Check the training log to confirm the loaded path and verify that the next update runs at step 52. If the checkpoint is already at ``runner.max_steps``, the run exits without running another step.

Explicit resume rejects any directory containing ``.in_progress``. Reasoning, Agent, and SuperMimic runs also accept ``runner.resume_dir: auto``, which skips incomplete directories and loads the latest complete checkpoint, or starts from scratch if none exists:

* **Reasoning and Agent**: Point ``runner.logger.log_path`` at the original experiment directory (which defaults to ``${runner.output_dir}/${runner.experiment_name}``). RLinf picks the highest complete step under its ``checkpoints/`` folder.
* **SuperMimic**: RLinf picks the highest step directory under ``checkpoints/`` that contains ``runner_state.json``.

Resume Faster with Persisted Groups
-----------------------------------

In asynchronous agentic runs using the session server, pair per-step checkpoints (``runner.enable_per_step_save: true`` or ``runner.save_interval: 1``) with ``session_server.disk_offload.persist_completed_groups: true``. On restart, RLinf replays completed rollout groups immediately without re-sending their prompts, and deletes persisted files once each step's checkpoint commits (including under asynchronous saving). See :ref:`session-server-persist-groups` for the full YAML setup, storage modes, and directory isolation rules.
